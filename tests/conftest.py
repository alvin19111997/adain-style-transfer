from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from PIL import Image

from adain.config import get_settings
from adain.decoder import Decoder
from adain.network import StyleTransferNet
from adain.runtime import seed_everything
from adain.vgg_encoder import VGGEncoder


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("ADAIN_ENVIRONMENT", "test")
    get_settings.cache_clear()
    seed_everything(0)
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def encoder() -> VGGEncoder:
    torch.manual_seed(0)
    return VGGEncoder(weights=None)


@pytest.fixture
def decoder() -> Decoder:
    return Decoder()


@pytest.fixture
def network(encoder: VGGEncoder, decoder: Decoder) -> StyleTransferNet:
    return StyleTransferNet(encoder, decoder)


@pytest.fixture(scope="session")
def onnx_model(encoder: VGGEncoder, tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from adain.export_onnx import export_onnx

    torch.manual_seed(1)
    network = StyleTransferNet(encoder, Decoder()).eval()
    return export_onnx(network, tmp_path_factory.mktemp("model") / "adain.onnx", sample_size=64)


@pytest.fixture
def image_dirs(tmp_path: Path) -> tuple[Path, Path]:
    content, style = tmp_path / "content", tmp_path / "style"
    for root, base in ((content, 40), (style, 160)):
        root.mkdir()
        for i in range(3):
            Image.new("RGB", (80, 64), (base + 20 * i, 90, 255 - base)).save(root / f"{i}.png")
    return content, style
