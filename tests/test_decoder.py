import pytest
import torch
from torch import nn

from adain.config import ModelConfig, PathsConfig
from adain.decoder import DECODER_SPEC, Decoder
from adain.network import StyleTransferNet
from adain.vgg_encoder import VGGEncoder


def test_decoder_upsamples_bottleneck(decoder: Decoder) -> None:
    out = decoder(torch.randn(2, 512, 8, 12))
    assert out.shape == (2, 3, 64, 96)
    assert decoder.upsample_factor == 8
    assert (decoder.in_channels, decoder.out_channels) == (512, 3)


def test_decoder_mirrors_encoder_depth(decoder: Decoder) -> None:
    convs = [m for m in decoder.modules() if isinstance(m, nn.Conv2d)]
    upsamples = [m for m in decoder.modules() if isinstance(m, nn.Upsample)]
    assert len(convs) == 9
    assert len(upsamples) == 3
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in decoder.modules())


def test_decoder_final_layer_is_linear(decoder: Decoder) -> None:
    assert isinstance(decoder.net[-1], nn.Conv2d)
    assert sum(isinstance(m, nn.ReLU) for m in decoder.net) == 8


def test_decoder_is_trainable(decoder: Decoder) -> None:
    params = list(decoder.parameters())
    assert params
    assert all(p.requires_grad for p in params)
    assert sum(p.numel() for p in params) == 3_505_219


def test_decoder_rejects_wrong_channels(decoder: Decoder) -> None:
    with pytest.raises(ValueError, match="expected"):
        decoder(torch.randn(1, 256, 8, 8))


def test_decoder_rejects_empty_spec() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Decoder(spec=("up",))


def test_custom_spec() -> None:
    small = Decoder(spec=((512, 16), "up", (16, 3)), reflection_padding=False)
    assert small(torch.randn(1, 512, 4, 4)).shape == (1, 3, 8, 8)
    assert DECODER_SPEC[0] == (512, 256)


@pytest.mark.parametrize("size", [(64, 64), (64, 96)])
def test_encoder_decoder_round_trip_shape(
    encoder: VGGEncoder, decoder: Decoder, size: tuple[int, int]
) -> None:
    images = torch.rand(1, 3, *size)
    assert decoder(encoder.encode(images)).shape == images.shape


def test_network_forward_shape_and_alpha(network: StyleTransferNet) -> None:
    content, style = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 48, 80)
    assert network(content, style).shape == content.shape
    zero_alpha = network.transfer(content, style, alpha=0.0).target
    torch.testing.assert_close(zero_alpha, network.encoder.encode(content))


def test_network_gradients_reach_only_decoder(network: StyleTransferNet) -> None:
    network.decoder.zero_grad()
    out = network(torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32))
    out.mean().backward()
    assert all(p.grad is not None for p in network.decoder.parameters())
    assert all(p.grad is None for p in network.encoder.parameters())


def test_from_config_resolves_weights() -> None:
    net = StyleTransferNet.from_config(
        ModelConfig(pretrained_encoder=False, reflection_padding=False), PathsConfig()
    )
    assert isinstance(net.encoder, VGGEncoder)
    assert all(m.padding_mode == "zeros" for m in net.decoder.modules() if isinstance(m, nn.Conv2d))
