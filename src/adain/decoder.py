"""Decoder mirroring the VGG-19 encoder from ``relu4_1`` back to RGB."""

from __future__ import annotations

from typing import Final, Literal

from torch import Tensor, nn

UpsampleToken = Literal["up"]
DecoderSpec = tuple[tuple[int, int] | UpsampleToken, ...]

DECODER_SPEC: Final[DecoderSpec] = (
    (512, 256),
    "up",
    (256, 256),
    (256, 256),
    (256, 256),
    (256, 128),
    "up",
    (128, 128),
    (128, 64),
    "up",
    (64, 64),
    (64, 3),
)


PaddingMode = Literal["zeros", "reflect"]


def _conv(in_ch: int, out_ch: int, padding_mode: PaddingMode) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode=padding_mode)


class Decoder(nn.Module):
    """Trainable inverse of the truncated VGG-19 encoder.

    Pooling layers are replaced by nearest-neighbour upsampling, and no normalisation
    layers are used, so the output carries the feature statistics injected by AdaIN.
    The final convolution has no activation; outputs are unbounded and should be
    clamped to ``[0, 1]`` only at inference time.

    Args:
        spec: Sequence of ``(in_channels, out_channels)`` convolutions and ``"up"`` tokens.
        reflection_padding: Use reflection instead of zero padding.
    """

    def __init__(
        self, spec: DecoderSpec = DECODER_SPEC, *, reflection_padding: bool = True
    ) -> None:
        super().__init__()
        padding_mode: PaddingMode = "reflect" if reflection_padding else "zeros"
        convs = [layer for layer in spec if layer != "up"]
        if not convs:
            raise ValueError("decoder spec must contain at least one convolution")
        last_conv = max(i for i, layer in enumerate(spec) if layer != "up")
        layers: list[nn.Module] = []
        for index, layer in enumerate(spec):
            if layer == "up":
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                continue
            in_ch, out_ch = layer
            layers.append(_conv(in_ch, out_ch, padding_mode))
            if index != last_conv:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.in_channels: int = convs[0][0]
        self.out_channels: int = convs[-1][1]
        self.upsample_factor: int = 2 ** (len(spec) - len(convs))

    def forward(self, features: Tensor) -> Tensor:
        """Map ``(N, 512, H, W)`` features to ``(N, 3, H * 8, W * 8)`` images."""
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(
                f"expected (N, {self.in_channels}, H, W) input, got {tuple(features.shape)}"
            )
        out: Tensor = self.net(features)
        return out
