"""Iteration-based decoder training with mixed precision, checkpointing and JSONL metrics."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from adain.config import PathsConfig, Settings, TrainConfig, get_settings
from adain.dataset import build_loader
from adain.losses import AdaINLoss, LossBreakdown
from adain.network import StyleTransferNet
from adain.runtime import resolve_device, seed_everything

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION: Final[int] = 1
CHECKPOINT_GLOB: Final[str] = "checkpoint_*.pt"
FINAL_DECODER: Final[str] = "decoder_final.pth"
METRICS_FILE: Final[str] = "metrics.jsonl"
_STYLE_SEED_OFFSET: Final[int] = 1_000_000_007

NetworkFactory = Callable[[], StyleTransferNet]


def learning_rate_at(iteration: int, base_lr: float, decay: float) -> float:
    """Inverse-time decay ``base_lr / (1 + decay * iteration)`` of the reference code."""
    if iteration < 0:
        raise ValueError(f"iteration must be non-negative, got {iteration}")
    return base_lr / (1.0 + decay * iteration)


@dataclass(frozen=True)
class AmpPolicy:
    """Resolved mixed-precision settings for a device."""

    enabled: bool
    dtype: torch.dtype
    use_scaler: bool


def amp_policy(device: torch.device, requested: bool) -> AmpPolicy:
    """Select autocast dtype and loss scaling for ``device``.

    CUDA devices with bfloat16 support use bf16 without a scaler; older CUDA devices use
    fp16 with dynamic loss scaling. All other devices train in float32.
    """
    if not requested or device.type != "cuda":
        return AmpPolicy(enabled=False, dtype=torch.float32, use_scaler=False)
    if torch.cuda.is_bf16_supported():
        return AmpPolicy(enabled=True, dtype=torch.bfloat16, use_scaler=False)
    return AmpPolicy(enabled=True, dtype=torch.float16, use_scaler=True)


@dataclass(frozen=True)
class StepResult:
    """Outcome of one optimisation step; tensors stay on device to avoid per-step syncs."""

    losses: LossBreakdown
    grad_norm: Tensor
    learning_rate: float
    skipped: bool


def latest_checkpoint(directory: Path) -> Path | None:
    """Return the checkpoint with the highest iteration in ``directory``, if any."""
    candidates = sorted(directory.glob(CHECKPOINT_GLOB))
    return candidates[-1] if candidates else None


def _atomic_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Trainer:
    """Optimise the decoder of a :class:`StyleTransferNet` with the AdaIN objective.

    Args:
        network: Transfer network; only its decoder is optimised.
        criterion: Loss sharing the network's frozen encoder.
        config: Optimisation hyperparameters.
        device: Compute device.
        checkpoint_dir: Directory for checkpoints and metrics.
        keep_last: Number of most recent checkpoints retained on disk.
        max_nonfinite_steps: Consecutive non-finite losses tolerated before aborting.
    """

    def __init__(
        self,
        network: StyleTransferNet,
        criterion: AdaINLoss,
        config: TrainConfig,
        *,
        device: torch.device,
        checkpoint_dir: Path,
        keep_last: int = 3,
        max_nonfinite_steps: int = 10,
    ) -> None:
        if keep_last < 1:
            raise ValueError("keep_last must be at least 1")
        self.device = device
        self.network = network.to(device)
        self.criterion = criterion
        self.config = config
        self.checkpoint_dir = checkpoint_dir
        self.metrics_path = checkpoint_dir / METRICS_FILE
        self.keep_last = keep_last
        self.max_nonfinite_steps = max_nonfinite_steps
        self.amp = amp_policy(device, config.mixed_precision)
        self.optimizer = torch.optim.Adam(network.decoder.parameters(), lr=config.learning_rate)
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp.use_scaler)
        self.iteration = 0
        self.skipped_steps = 0
        self._nonfinite_streak = 0

    def _set_learning_rate(self) -> float:
        lr = learning_rate_at(self.iteration, self.config.learning_rate, self.config.lr_decay)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def step(self, content: Tensor, style: Tensor) -> StepResult:
        """Run one forward/backward/update on a content and style batch.

        Raises:
            FloatingPointError: After ``max_nonfinite_steps`` consecutive non-finite losses.
        """
        self.network.train()
        lr = self._set_learning_rate()
        content = content.to(self.device, non_blocking=True)
        style = style.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=self.amp.dtype, enabled=self.amp.enabled):
            feats = self.network.transfer(content, style)
            generated = self.network.decoder(feats.target)
            losses: LossBreakdown = self.criterion(generated, feats.target, feats.style_features)
        self.iteration += 1

        if not torch.isfinite(losses.total):
            self._nonfinite_streak += 1
            self.skipped_steps += 1
            logger.warning("non-finite loss at iteration %d; step skipped", self.iteration)
            if self._nonfinite_streak >= self.max_nonfinite_steps:
                raise FloatingPointError(
                    f"{self._nonfinite_streak} consecutive non-finite losses at {self.iteration}"
                )
            nan = torch.tensor(math.nan, device=self.device)
            return StepResult(_detach(losses), nan, lr, skipped=True)
        self._nonfinite_streak = 0

        torch.autograd.backward(self.scaler.scale(losses.total))
        self.scaler.unscale_(self.optimizer)
        max_norm = self.config.grad_clip_norm if self.config.grad_clip_norm else math.inf
        grad_norm = clip_grad_norm_(self.network.decoder.parameters(), max_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return StepResult(_detach(losses), grad_norm.detach(), lr, skipped=False)

    def fit(
        self,
        content_batches: Iterator[Tensor],
        style_batches: Iterator[Tensor],
        max_iterations: int,
    ) -> dict[str, Any]:
        """Train until ``self.iteration == max_iterations``, logging and checkpointing.

        Returns:
            The last metrics record written.
        """
        record: dict[str, Any] = {"iteration": self.iteration}
        window_start, window_steps = time.perf_counter(), 0
        while self.iteration < max_iterations:
            result = self.step(next(content_batches), next(style_batches))
            window_steps += 1
            done = self.iteration == max_iterations
            if done or self.iteration % self.config.log_interval == 0:
                elapsed = time.perf_counter() - window_start
                record = self._log(result, window_steps / max(elapsed, 1e-9))
                window_start, window_steps = time.perf_counter(), 0
            if done or self.iteration % self.config.checkpoint_interval == 0:
                self.save_checkpoint()
        return record

    def _log(self, result: StepResult, iterations_per_second: float) -> dict[str, Any]:
        record: dict[str, Any] = {
            "iteration": self.iteration,
            "loss": _finite_or_none(result.losses.total),
            "content_loss": _finite_or_none(result.losses.content),
            "style_loss": _finite_or_none(result.losses.style),
            "grad_norm": _finite_or_none(result.grad_norm),
            "lr": result.learning_rate,
            "it_per_s": round(iterations_per_second, 3),
            "skipped_steps": self.skipped_steps,
        }
        if self.amp.use_scaler:
            record["loss_scale"] = self.scaler.get_scale()
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        logger.info(
            "iter %d loss %s content %s style %s lr %.2e %.2f it/s",
            record["iteration"],
            record["loss"],
            record["content_loss"],
            record["style_loss"],
            record["lr"],
            record["it_per_s"],
        )
        return record

    def save_checkpoint(self) -> Path:
        """Atomically write decoder, optimizer, scaler and RNG state; prune old checkpoints."""
        payload: dict[str, Any] = {
            "version": CHECKPOINT_VERSION,
            "iteration": self.iteration,
            "skipped_steps": self.skipped_steps,
            "decoder": self.network.decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.config.model_dump(mode="json"),
            "torch_rng": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            payload["cuda_rng"] = torch.cuda.get_rng_state_all()
        path = self.checkpoint_dir / f"checkpoint_{self.iteration:08d}.pt"
        _atomic_save(payload, path)
        for stale in sorted(self.checkpoint_dir.glob(CHECKPOINT_GLOB))[: -self.keep_last]:
            stale.unlink(missing_ok=True)
        return path

    def load_checkpoint(self, path: Path) -> None:
        """Restore training state written by :meth:`save_checkpoint`.

        Raises:
            ValueError: If the checkpoint version is unsupported.
        """
        payload = torch.load(path, map_location=self.device, weights_only=True)
        if payload.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version {payload.get('version')!r}")
        self.network.decoder.load_state_dict(payload["decoder"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        self.iteration = int(payload["iteration"])
        self.skipped_steps = int(payload["skipped_steps"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        if "cuda_rng" in payload and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
        logger.info("resumed from %s at iteration %d", path, self.iteration)

    def export_decoder(self, path: Path) -> Path:
        """Atomically write the decoder ``state_dict`` alone, for inference and export."""
        _atomic_save(self.network.decoder.state_dict(), path)
        return path


def _detach(losses: LossBreakdown) -> LossBreakdown:
    return LossBreakdown(*(t.detach() for t in losses))


def _finite_or_none(value: Tensor) -> float | None:
    number = float(value.item())
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts of a completed training run."""

    network: StyleTransferNet
    decoder_path: Path
    final_metrics: dict[str, Any]


def run_training(
    settings: Settings,
    *,
    max_iterations: int | None = None,
    resume: bool = False,
    network_factory: NetworkFactory | None = None,
) -> TrainingResult:
    """Train a decoder end to end from configuration.

    Seeds all RNGs before building the network so runs with equal seeds share an
    initialisation. On resume, loader seeds are offset by the restored iteration so the
    data order does not replay from the start.

    Args:
        settings: Resolved configuration.
        max_iterations: Overrides ``settings.train.max_iterations``.
        resume: Continue from the latest checkpoint in ``settings.paths.checkpoint_dir``.
        network_factory: Builds the network; defaults to :meth:`StyleTransferNet.from_config`.
    """
    cfg, paths = settings.train, settings.paths
    seed_everything(cfg.seed)
    device = resolve_device(settings.device)
    network = (
        network_factory()
        if network_factory
        else StyleTransferNet.from_config(settings.model, paths)
    )
    criterion = AdaINLoss(
        network.encoder,
        content_weight=cfg.content_weight,
        style_weight=cfg.style_weight,
        eps=settings.model.eps,
    )
    trainer = Trainer(network, criterion, cfg, device=device, checkpoint_dir=paths.checkpoint_dir)
    if resume and (checkpoint := latest_checkpoint(paths.checkpoint_dir)) is not None:
        trainer.load_checkpoint(checkpoint)

    pin = device.type == "cuda"
    offset = cfg.seed + trainer.iteration
    content_loader = build_loader(paths.content_dir, cfg, seed=offset, pin_memory=pin)
    style_loader = build_loader(
        paths.style_dir, cfg, seed=offset + _STYLE_SEED_OFFSET, pin_memory=pin
    )
    metrics = trainer.fit(
        iter(content_loader), iter(style_loader), max_iterations or cfg.max_iterations
    )
    decoder_path = trainer.export_decoder(paths.checkpoint_dir / FINAL_DECODER)
    return TrainingResult(network=network, decoder_path=decoder_path, final_metrics=metrics)


def with_overrides(
    settings: Settings,
    *,
    train: dict[str, Any] | None = None,
    paths: dict[str, Any] | None = None,
) -> Settings:
    """Return a copy of ``settings`` with validated section overrides."""
    update: dict[str, Any] = {}
    if train:
        update["train"] = TrainConfig.model_validate({**settings.train.model_dump(), **train})
    if paths:
        update["paths"] = PathsConfig.model_validate({**settings.paths.model_dump(), **paths})
    return settings.model_copy(update=update)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AdaIN decoder.")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--content-weight", type=float)
    parser.add_argument("--style-weight", type=float)
    parser.add_argument("--content-dir", type=Path)
    parser.add_argument("--style-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: ``adain-train``."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_overrides = {
        key: value
        for key, value in {
            "max_iterations": args.max_iterations,
            "batch_size": args.batch_size,
            "content_weight": args.content_weight,
            "style_weight": args.style_weight,
        }.items()
        if value is not None
    }
    path_overrides = {
        key: value
        for key, value in {
            "content_dir": args.content_dir,
            "style_dir": args.style_dir,
            "checkpoint_dir": args.checkpoint_dir,
        }.items()
        if value is not None
    }
    settings = with_overrides(get_settings(), train=train_overrides, paths=path_overrides)
    result = run_training(settings, resume=args.resume)
    logger.info("decoder written to %s", result.decoder_path)
