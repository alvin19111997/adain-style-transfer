from collections.abc import Iterator

import pytest
import torch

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
