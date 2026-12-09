from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision.models import vgg19

from adain.vgg_encoder import ENCODER_CHANNELS, ENCODER_STRIDES, EncoderFeatures, VGGEncoder


@pytest.mark.parametrize(("height", "width"), [(64, 64), (96, 128)])
def test_feature_shapes(encoder: VGGEncoder, height: int, width: int) -> None:
    feats = encoder(torch.rand(2, 3, height, width))
    assert isinstance(feats, EncoderFeatures)
    for feat, channels, stride in zip(feats, ENCODER_CHANNELS, ENCODER_STRIDES, strict=True):
        assert feat.shape == (2, channels, height // stride, width // stride)


def test_odd_input_uses_ceil_pooling(encoder: VGGEncoder) -> None:
    feats = encoder(torch.rand(1, 3, 63, 65))
    assert feats.relu4_1.shape[-2:] == (8, 9)


def test_relu_outputs_are_non_negative(encoder: VGGEncoder) -> None:
    feats = encoder(torch.rand(1, 3, 32, 32))
    assert all(bool((f >= 0).all()) for f in feats)


def test_encode_returns_bottleneck(encoder: VGGEncoder) -> None:
    x = torch.rand(1, 3, 32, 32)
    torch.testing.assert_close(encoder.encode(x), encoder(x).relu4_1)


def test_encoder_is_frozen_and_pinned_to_eval(encoder: VGGEncoder) -> None:
    assert not any(p.requires_grad for p in encoder.parameters())
    encoder.train()
    assert not encoder.training
    assert all(not m.training for m in encoder.modules())


def test_encoder_uses_reflection_padding(encoder: VGGEncoder) -> None:
    convs = [m for m in encoder.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 9
    assert all(c.padding_mode == "reflect" for c in convs)


def test_zero_padding_option() -> None:
    enc = VGGEncoder(weights=None, reflection_padding=False)
    assert all(m.padding_mode == "zeros" for m in enc.modules() if isinstance(m, nn.Conv2d))


def test_imagenet_normalisation(encoder: VGGEncoder) -> None:
    mean_image = encoder.mean.expand(1, 3, 4, 4)
    torch.testing.assert_close(encoder.normalize(mean_image), torch.zeros(1, 3, 4, 4))


@pytest.mark.parametrize("shape", [(3, 32, 32), (1, 1, 32, 32), (1, 4, 32, 32)])
def test_rejects_invalid_input(encoder: VGGEncoder, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="expected"):
        encoder(torch.rand(*shape))


@pytest.mark.parametrize("prefixed", [False, True])
def test_loads_state_dict_from_path(tmp_path: Path, prefixed: bool) -> None:
    reference = vgg19(weights=None)
    state = reference.state_dict() if prefixed else reference.features.state_dict()
    path = tmp_path / "vgg19.pth"
    torch.save(state, path)
    enc = VGGEncoder(weights=path)
    torch.testing.assert_close(enc.slices[0][0].weight, reference.features[0].weight)
    torch.testing.assert_close(enc.slices[3][-2].weight, reference.features[19].weight)


def test_rejects_non_state_dict_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.pth"
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError, match="state dict"):
        VGGEncoder(weights=path)


@pytest.mark.slow
def test_imagenet_weights_load() -> None:
    enc = VGGEncoder(weights="imagenet")
    assert enc(torch.rand(1, 3, 32, 32)).relu4_1.shape == (1, 512, 4, 4)
