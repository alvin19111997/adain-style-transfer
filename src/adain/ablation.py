"""Content-style trade-off ablations over inference ``alpha`` and training ``style_weight``."""

from __future__ import annotations

import argparse
import csv
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch import Tensor

from adain.config import Settings, get_settings
from adain.dataset import load_batch, overlapping_images
from adain.losses import content_loss, style_loss
from adain.network import StyleTransferNet
from adain.train import NetworkFactory, run_training, with_overrides

logger = logging.getLogger(__name__)

DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_STYLE_WEIGHTS: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0)


@dataclass(frozen=True)
class AblationRow:
    """Perceptual distances of stylised outputs for one configuration.

    ``content_distance`` is the ``relu4_1`` MSE to the *original content* features and
    ``style_distance`` the multi-layer mean/std loss to the style features, both measured
    on clamped ``[0, 1]`` outputs as served at inference time.
    """

    style_weight: float | None
    alpha: float
    content_distance: float
    style_distance: float


@torch.no_grad()
def evaluate(
    network: StyleTransferNet, content: Tensor, style: Tensor, alpha: float, eps: float = 1e-5
) -> tuple[float, float]:
    """Return ``(content_distance, style_distance)`` for one alpha on a fixed batch."""
    was_training = network.training
    network.eval()
    try:
        generated = network(content, style, alpha).clamp(0.0, 1.0)
        gen_feats = network.encoder(generated)
        content_feat = network.encoder.encode(content)
        style_feats = network.encoder(style)
        c_dist = content_loss(gen_feats.relu4_1, content_feat).item()
        s_dist = style_loss(gen_feats, style_feats, eps).item()
    finally:
        network.train(was_training)
    return c_dist, s_dist


def alpha_sweep(
    network: StyleTransferNet,
    content: Tensor,
    style: Tensor,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    *,
    style_weight: float | None = None,
) -> list[AblationRow]:
    """Evaluate ``network`` at each alpha on the same content and style batch."""
    device = next(network.decoder.parameters()).device
    content, style = content.to(device), style.to(device)
    rows = []
    for alpha in alphas:
        c_dist, s_dist = evaluate(network, content, style, alpha)
        rows.append(AblationRow(style_weight, alpha, c_dist, s_dist))
    return rows


def style_weight_sweep(
    settings: Settings,
    style_weights: Sequence[float],
    *,
    iterations: int,
    content: Tensor,
    style: Tensor,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    output_dir: Path,
    network_factory: NetworkFactory | None = None,
) -> list[AblationRow]:
    """Train one decoder per style weight from a shared seed, then sweep alpha on each.

    Each run writes checkpoints and metrics to ``output_dir / "sw_<weight>"``.
    """
    if not style_weights:
        raise ValueError("at least one style weight is required")
    rows: list[AblationRow] = []
    for weight in style_weights:
        run_settings = with_overrides(
            settings,
            train={"style_weight": weight},
            paths={"checkpoint_dir": output_dir / f"sw_{weight:g}"},
        )
        logger.info("training style_weight=%g for %d iterations", weight, iterations)
        result = run_training(
            run_settings, max_iterations=iterations, network_factory=network_factory
        )
        rows.extend(alpha_sweep(result.network, content, style, alphas, style_weight=weight))
    return rows


def write_csv(rows: Sequence[AblationRow], path: Path) -> Path:
    """Write rows as CSV with a header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(AblationRow)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    return path


def format_markdown(rows: Sequence[AblationRow]) -> str:
    """Render rows as a Markdown table."""
    lines = [
        "| style_weight | alpha | content_distance | style_distance |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        weight = "-" if row.style_weight is None else f"{row.style_weight:g}"
        cells = (
            weight,
            f"{row.alpha:.2f}",
            f"{row.content_distance:.4f}",
            f"{row.style_distance:.4f}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the alpha / style_weight ablation.")
    parser.add_argument("--style-weights", type=float, nargs="+", default=DEFAULT_STYLE_WEIGHTS)
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--iterations", type=int, default=5_000)
    parser.add_argument("--eval-images", type=int, default=8)
    parser.add_argument("--eval-size", type=int, default=256)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--eval-content-dir", type=Path, help="Held-out content images (default: training set)."
    )
    parser.add_argument(
        "--eval-style-dir", type=Path, help="Held-out style images (default: training set)."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: ``adain-ablate``."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    output_dir = args.output_dir or settings.paths.artifact_dir / "ablation"
    content_dir = args.eval_content_dir or settings.paths.content_dir
    style_dir = args.eval_style_dir or settings.paths.style_dir
    for kind, eval_dir, train_dir in (
        ("content", content_dir, settings.paths.content_dir),
        ("style", style_dir, settings.paths.style_dir),
    ):
        if shared := overlapping_images(eval_dir, train_dir):
            logger.warning(
                "%d evaluation %s images overlap the training set; distances are optimistic",
                len(shared),
                kind,
            )
    content = load_batch(content_dir, args.eval_images, args.eval_size)
    style = load_batch(style_dir, args.eval_images, args.eval_size)
    count = min(len(content), len(style))
    rows = style_weight_sweep(
        settings,
        args.style_weights,
        iterations=args.iterations,
        content=content[:count],
        style=style[:count],
        alphas=args.alphas,
        output_dir=output_dir,
    )
    write_csv(rows, output_dir / "ablation.csv")
    table = format_markdown(rows)
    (output_dir / "ablation.md").write_text(table + "\n", encoding="utf-8")
    print(table)
