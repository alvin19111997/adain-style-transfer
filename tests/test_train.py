import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from adain.config import PathsConfig, Settings, TrainConfig
from adain.decoder import Decoder
from adain.losses import AdaINLoss, LossBreakdown
from adain.network import StyleTransferNet
from adain.train import (
    FINAL_DECODER,
    METRICS_FILE,
    Trainer,
    amp_policy,
    latest_checkpoint,
    learning_rate_at,
    main,
    run_training,
    with_overrides,
)
from adain.vgg_encoder import VGGEncoder

CPU = torch.device("cpu")


def _config(**overrides: Any) -> TrainConfig:
    base: dict[str, Any] = {
        "image_size": 64,
        "crop_size": 32,
        "batch_size": 2,
        "num_workers": 0,
        "mixed_precision": False,
        "log_interval": 2,
        "checkpoint_interval": 2,
        "learning_rate": 1e-3,
    }
    return TrainConfig(**{**base, **overrides})


def _stream(seed: int, skip: int = 0) -> Iterator[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    count = 0
    while True:
        batch = torch.rand(2, 3, 32, 32, generator=generator)
        count += 1
        if count > skip:
            yield batch


def _seeded_network(encoder: VGGEncoder, seed: int = 7) -> StyleTransferNet:
    torch.manual_seed(seed)
    return StyleTransferNet(encoder, Decoder())


def _trainer(network: StyleTransferNet, directory: Path, **kwargs: Any) -> Trainer:
    config = kwargs.pop("config", _config())
    return Trainer(
        network, AdaINLoss(network.encoder), config, device=CPU, checkpoint_dir=directory, **kwargs
    )


def _read_metrics(directory: Path) -> list[dict[str, Any]]:
    lines = (directory / METRICS_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_learning_rate_schedule() -> None:
    assert learning_rate_at(0, 1e-4, 5e-5) == pytest.approx(1e-4)
    assert learning_rate_at(1_000, 1e-4, 5e-5) == pytest.approx(1e-4 / 1.05)
    assert learning_rate_at(500, 1e-4, 0.0) == pytest.approx(1e-4)
    with pytest.raises(ValueError, match="non-negative"):
        learning_rate_at(-1, 1e-4, 5e-5)


def test_amp_policy_cpu_and_disabled() -> None:
    assert not amp_policy(CPU, requested=True).enabled
    assert not amp_policy(torch.device("cuda"), requested=False).enabled


@pytest.mark.parametrize(
    ("bf16", "dtype", "scaler"), [(True, torch.bfloat16, False), (False, torch.float16, True)]
)
def test_amp_policy_cuda(
    monkeypatch: pytest.MonkeyPatch, bf16: bool, dtype: torch.dtype, scaler: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16)
    policy = amp_policy(torch.device("cuda"), requested=True)
    assert policy.enabled
    assert policy.dtype == dtype
    assert policy.use_scaler is scaler


def test_trainer_rejects_invalid_keep_last(network: StyleTransferNet, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="keep_last"):
        _trainer(network, tmp_path, keep_last=0)


def test_step_updates_only_decoder(network: StyleTransferNet, tmp_path: Path) -> None:
    trainer = _trainer(network, tmp_path)
    decoder_before = [p.clone() for p in network.decoder.parameters()]
    encoder_before = [p.clone() for p in network.encoder.parameters()]
    result = trainer.step(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32))
    assert trainer.iteration == 1
    assert not result.skipped
    assert torch.isfinite(result.losses.total)
    assert result.grad_norm > 0
    assert result.learning_rate == pytest.approx(1e-3)
    assert any(
        not torch.equal(a, b)
        for a, b in zip(decoder_before, network.decoder.parameters(), strict=True)
    )
    for before, after in zip(encoder_before, network.encoder.parameters(), strict=True):
        assert torch.equal(before, after)


def test_step_applies_learning_rate_decay(network: StyleTransferNet, tmp_path: Path) -> None:
    trainer = _trainer(network, tmp_path, config=_config(lr_decay=0.5))
    trainer.iteration = 2
    result = trainer.step(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32))
    assert result.learning_rate == pytest.approx(1e-3 / 2.0)
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3 / 2.0)


def test_gradient_clipping_bounds_update(network: StyleTransferNet, tmp_path: Path) -> None:
    trainer = _trainer(network, tmp_path, config=_config(grad_clip_norm=1e-3))
    trainer.step(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32))
    grads = [p.grad for p in network.decoder.parameters() if p.grad is not None]
    total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    assert total.item() <= 1e-3 * (1 + 1e-4)


def test_fit_logs_and_checkpoints_on_interval(network: StyleTransferNet, tmp_path: Path) -> None:
    trainer = _trainer(network, tmp_path, keep_last=5)
    record = trainer.fit(_stream(1), _stream(2), max_iterations=5)
    metrics = _read_metrics(tmp_path)
    assert [m["iteration"] for m in metrics] == [2, 4, 5]
    assert record == metrics[-1]
    assert all(math.isfinite(m["loss"]) and m["it_per_s"] > 0 for m in metrics)
    names = sorted(p.name for p in tmp_path.glob("checkpoint_*.pt"))
    assert names == ["checkpoint_00000002.pt", "checkpoint_00000004.pt", "checkpoint_00000005.pt"]


def test_checkpoint_pruning_and_atomicity(network: StyleTransferNet, tmp_path: Path) -> None:
    trainer = _trainer(network, tmp_path, config=_config(checkpoint_interval=1), keep_last=2)
    trainer.fit(_stream(1), _stream(2), max_iterations=4)
    assert sorted(p.name for p in tmp_path.glob("checkpoint_*.pt")) == [
        "checkpoint_00000003.pt",
        "checkpoint_00000004.pt",
    ]
    assert not list(tmp_path.glob("*.tmp"))
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint_00000004.pt"
    assert latest_checkpoint(tmp_path / "empty") is None


def test_resume_matches_uninterrupted_run(encoder: VGGEncoder, tmp_path: Path) -> None:
    reference = _trainer(_seeded_network(encoder), tmp_path / "ref")
    reference.fit(_stream(1), _stream(2), max_iterations=4)

    first = _trainer(_seeded_network(encoder), tmp_path / "run")
    first.fit(_stream(1), _stream(2), max_iterations=2)
    resumed = _trainer(_seeded_network(encoder, seed=99), tmp_path / "run")
    checkpoint = latest_checkpoint(tmp_path / "run")
    assert checkpoint is not None
    resumed.load_checkpoint(checkpoint)
    assert resumed.iteration == 2
    resumed.fit(_stream(1, skip=2), _stream(2, skip=2), max_iterations=4)

    for ref, res in zip(
        reference.network.decoder.parameters(), resumed.network.decoder.parameters(), strict=True
    ):
        torch.testing.assert_close(res, ref)


def test_load_rejects_unknown_version(network: StyleTransferNet, tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"version": 99}, path)
    with pytest.raises(ValueError, match="unsupported checkpoint version"):
        _trainer(network, tmp_path).load_checkpoint(path)


def _nan_losses(*_: Any, **__: Any) -> LossBreakdown:
    nan = torch.tensor(math.nan)
    return LossBreakdown(nan, nan, nan)


def test_nonfinite_loss_is_skipped_and_logged_as_null(
    network: StyleTransferNet, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer(network, tmp_path, config=_config(log_interval=1))
    monkeypatch.setattr(trainer.criterion, "forward", _nan_losses)
    before = [p.clone() for p in network.decoder.parameters()]
    trainer.fit(_stream(1), _stream(2), max_iterations=2)
    assert trainer.skipped_steps == 2
    for b, a in zip(before, network.decoder.parameters(), strict=True):
        assert torch.equal(b, a)
    metrics = _read_metrics(tmp_path)
    assert metrics[-1]["loss"] is None
    assert metrics[-1]["skipped_steps"] == 2


def test_consecutive_nonfinite_losses_abort(
    network: StyleTransferNet, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer(network, tmp_path, max_nonfinite_steps=3)
    monkeypatch.setattr(trainer.criterion, "forward", _nan_losses)
    batch = torch.rand(2, 3, 32, 32)
    for _ in range(2):
        assert trainer.step(batch, batch).skipped
    with pytest.raises(FloatingPointError, match="3 consecutive"):
        trainer.step(batch, batch)


def test_export_decoder_round_trip(network: StyleTransferNet, tmp_path: Path) -> None:
    path = _trainer(network, tmp_path).export_decoder(tmp_path / "decoder.pth")
    restored = Decoder()
    restored.load_state_dict(torch.load(path, weights_only=True))
    for a, b in zip(restored.parameters(), network.decoder.parameters(), strict=True):
        assert torch.equal(a, b)


def _settings(image_dirs: tuple[Path, Path], checkpoint_dir: Path, **train: Any) -> Settings:
    content, style = image_dirs
    return Settings(
        device="cpu",
        paths=PathsConfig(content_dir=content, style_dir=style, checkpoint_dir=checkpoint_dir),
        train=_config(**train),
    )


def test_run_training_end_to_end_with_resume(
    encoder: VGGEncoder, image_dirs: tuple[Path, Path], tmp_path: Path
) -> None:
    ckpt = tmp_path / "ckpt"
    settings = _settings(image_dirs, ckpt, max_iterations=3)

    def factory() -> StyleTransferNet:
        return StyleTransferNet(encoder, Decoder())

    result = run_training(settings, network_factory=factory)
    assert result.final_metrics["iteration"] == 3
    assert result.decoder_path == ckpt / FINAL_DECODER
    assert result.decoder_path.is_file()

    resumed = run_training(settings, max_iterations=5, resume=True, network_factory=factory)
    assert resumed.final_metrics["iteration"] == 5
    assert [m["iteration"] for m in _read_metrics(ckpt)] == [2, 3, 4, 5]


def test_with_overrides_validates(image_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    settings = _settings(image_dirs, tmp_path)
    updated = with_overrides(settings, train={"style_weight": 3.0}, paths={"checkpoint_dir": "x"})
    assert updated.train.style_weight == 3.0
    assert updated.paths.checkpoint_dir == Path("x")
    assert settings.train.style_weight == 10.0
    with pytest.raises(ValidationError):
        with_overrides(settings, train={"crop_size": 128})


def test_cli_trains_and_writes_decoder(
    image_dirs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in {
        "ADAIN_DEVICE": "cpu",
        "ADAIN_MODEL__PRETRAINED_ENCODER": "false",
        "ADAIN_TRAIN__IMAGE_SIZE": "64",
        "ADAIN_TRAIN__CROP_SIZE": "32",
        "ADAIN_TRAIN__NUM_WORKERS": "0",
    }.items():
        monkeypatch.setenv(key, value)
    content, style = image_dirs
    ckpt = tmp_path / "cli"
    main(
        [
            "--content-dir", str(content),
            "--style-dir", str(style),
            "--checkpoint-dir", str(ckpt),
            "--max-iterations", "2",
            "--batch-size", "2",
            "--style-weight", "5",
        ]
    )  # fmt: skip
    assert (ckpt / FINAL_DECODER).is_file()
    assert latest_checkpoint(ckpt) == ckpt / "checkpoint_00000002.pt"
    saved = torch.load(ckpt / "checkpoint_00000002.pt", weights_only=True)
    assert saved["config"]["style_weight"] == 5.0
