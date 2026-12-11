import csv
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from adain.ablation import (
    AblationRow,
    alpha_sweep,
    evaluate,
    format_markdown,
    main,
    style_weight_sweep,
    write_csv,
)
from adain.config import PathsConfig, Settings, TrainConfig
from adain.dataset import load_batch
from adain.decoder import Decoder
from adain.network import StyleTransferNet
from adain.train import FINAL_DECODER
from adain.vgg_encoder import VGGEncoder


def _batch(seed: int) -> torch.Tensor:
    return torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def test_evaluate_returns_finite_distances_and_restores_mode(network: StyleTransferNet) -> None:
    network.train()
    c_dist, s_dist = evaluate(network, _batch(1), _batch(2), alpha=1.0)
    for value in (c_dist, s_dist):
        assert math.isfinite(value)
        assert value >= 0.0
    assert network.decoder.training


def test_evaluate_does_not_track_gradients(network: StyleTransferNet) -> None:
    evaluate(network, _batch(1), _batch(2), alpha=0.5)
    assert all(p.grad is None for p in network.decoder.parameters())


def test_alpha_sweep_rows(network: StyleTransferNet) -> None:
    rows = alpha_sweep(network, _batch(1), _batch(2), alphas=(0.0, 0.5, 1.0))
    assert [r.alpha for r in rows] == [0.0, 0.5, 1.0]
    assert all(r.style_weight is None for r in rows)
    assert len({r.style_distance for r in rows}) == 3


def test_style_weight_sweep_trains_one_decoder_per_weight(
    encoder: VGGEncoder, image_dirs: tuple[Path, Path], tmp_path: Path
) -> None:
    content, style = image_dirs
    settings = Settings(
        device="cpu",
        paths=PathsConfig(content_dir=content, style_dir=style),
        train=TrainConfig(
            image_size=64, crop_size=32, batch_size=2, num_workers=0, mixed_precision=False
        ),
    )

    def factory() -> StyleTransferNet:
        return StyleTransferNet(encoder, Decoder())

    rows = style_weight_sweep(
        settings,
        [1.0, 10.0],
        iterations=2,
        content=load_batch(content, 2, 32),
        style=load_batch(style, 2, 32),
        alphas=(0.0, 1.0),
        output_dir=tmp_path / "ablation",
        network_factory=factory,
    )
    assert [(r.style_weight, r.alpha) for r in rows] == [
        (1.0, 0.0),
        (1.0, 1.0),
        (10.0, 0.0),
        (10.0, 1.0),
    ]
    for name in ("sw_1", "sw_10"):
        assert (tmp_path / "ablation" / name / FINAL_DECODER).is_file()


def test_style_weight_sweep_requires_weights(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        style_weight_sweep(
            Settings(),
            [],
            iterations=1,
            content=_batch(1),
            style=_batch(2),
            output_dir=tmp_path,
        )


def test_write_csv_and_markdown(tmp_path: Path) -> None:
    rows = [AblationRow(None, 0.5, 1.25, 2.5), AblationRow(10.0, 1.0, 3.0, 0.125)]
    path = write_csv(rows, tmp_path / "out" / "ablation.csv")
    with path.open(encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert records[1] == {
        "style_weight": "10.0",
        "alpha": "1.0",
        "content_distance": "3.0",
        "style_distance": "0.125",
    }
    table = format_markdown(rows).splitlines()
    assert table[0].startswith("| style_weight |")
    assert table[2] == "| - | 0.50 | 1.2500 | 2.5000 |"
    assert table[3] == "| 10 | 1.00 | 3.0000 | 0.1250 |"


def test_load_batch(image_dirs: tuple[Path, Path]) -> None:
    batch = load_batch(image_dirs[0], 10, 32)
    assert batch.shape == (3, 3, 32, 32)
    torch.testing.assert_close(batch, load_batch(image_dirs[0], 10, 32))
    with pytest.raises(ValueError, match="positive"):
        load_batch(image_dirs[0], 0, 32)


def test_cli_writes_csv_and_table(
    image_dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    content, style = image_dirs
    env: dict[str, Any] = {
        "ADAIN_DEVICE": "cpu",
        "ADAIN_MODEL__PRETRAINED_ENCODER": "false",
        "ADAIN_PATHS__CONTENT_DIR": str(content),
        "ADAIN_PATHS__STYLE_DIR": str(style),
        "ADAIN_TRAIN__IMAGE_SIZE": "64",
        "ADAIN_TRAIN__CROP_SIZE": "32",
        "ADAIN_TRAIN__BATCH_SIZE": "2",
        "ADAIN_TRAIN__NUM_WORKERS": "0",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    out = tmp_path / "abl"
    main(
        [
            "--style-weights", "1", "5",
            "--alphas", "0", "1",
            "--iterations", "1",
            "--eval-images", "2",
            "--eval-size", "32",
            "--output-dir", str(out),
        ]
    )  # fmt: skip
    assert (out / "ablation.csv").is_file()
    assert (out / "ablation.md").read_text(encoding="utf-8").count("\n") == 6
    assert "| 5 | 1.00 |" in capsys.readouterr().out


def test_cli_uses_held_out_eval_dirs(
    image_dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    content, style = image_dirs
    held_out = tmp_path / "held_out"
    held_out.mkdir()
    for i in range(2):
        (content / f"{i}.png").replace(held_out / f"{i}.png")
    for key, value in {
        "ADAIN_DEVICE": "cpu",
        "ADAIN_MODEL__PRETRAINED_ENCODER": "false",
        "ADAIN_PATHS__CONTENT_DIR": str(content),
        "ADAIN_PATHS__STYLE_DIR": str(style),
        "ADAIN_TRAIN__IMAGE_SIZE": "64",
        "ADAIN_TRAIN__CROP_SIZE": "32",
        "ADAIN_TRAIN__BATCH_SIZE": "1",
        "ADAIN_TRAIN__NUM_WORKERS": "0",
    }.items():
        monkeypatch.setenv(key, value)
    out = tmp_path / "abl"
    main(
        [
            "--style-weights", "1",
            "--alphas", "1",
            "--iterations", "1",
            "--eval-images", "2",
            "--eval-size", "32",
            "--output-dir", str(out),
            "--eval-content-dir", str(held_out),
        ]
    )  # fmt: skip
    assert (out / "ablation.csv").is_file()
    assert "overlap the training set" in caplog.text


def test_cli_does_not_warn_when_both_eval_sets_are_held_out(
    image_dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    content, style = image_dirs
    held_content, held_style = tmp_path / "held_content", tmp_path / "held_style"
    held_content.mkdir()
    held_style.mkdir()
    for i in range(2):
        (content / f"{i}.png").replace(held_content / f"{i}.png")
        (style / f"{i}.png").replace(held_style / f"{i}.png")
    for key, value in {
        "ADAIN_DEVICE": "cpu",
        "ADAIN_MODEL__PRETRAINED_ENCODER": "false",
        "ADAIN_PATHS__CONTENT_DIR": str(content),
        "ADAIN_PATHS__STYLE_DIR": str(style),
        "ADAIN_TRAIN__IMAGE_SIZE": "64",
        "ADAIN_TRAIN__CROP_SIZE": "32",
        "ADAIN_TRAIN__BATCH_SIZE": "1",
        "ADAIN_TRAIN__NUM_WORKERS": "0",
    }.items():
        monkeypatch.setenv(key, value)
    main(
        [
            "--style-weights", "1",
            "--alphas", "1",
            "--iterations", "1",
            "--eval-images", "2",
            "--eval-size", "32",
            "--output-dir", str(tmp_path / "abl"),
            "--eval-content-dir", str(held_content),
            "--eval-style-dir", str(held_style),
        ]
    )  # fmt: skip
    assert "overlap the training set" not in caplog.text
