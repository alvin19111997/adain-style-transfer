"""Frozen VGG-19 feature extractor truncated at ``relu4_1``."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, NamedTuple

import torch
from torch import Tensor, nn
from torchvision.models import VGG19_Weights, vgg19

IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

_SLICE_BOUNDS: Final[tuple[tuple[int, int], ...]] = ((0, 2), (2, 7), (7, 12), (12, 21))
_RELU4_1_END: Final[int] = 21

EncoderWeights = Literal["imagenet"] | Path | None


class EncoderFeatures(NamedTuple):
    """Activations at the four layers used by AdaIN."""

    relu1_1: Tensor
    relu2_1: Tensor
    relu3_1: Tensor
    relu4_1: Tensor


ENCODER_CHANNELS: Final[tuple[int, int, int, int]] = (64, 128, 256, 512)
ENCODER_STRIDES: Final[tuple[int, int, int, int]] = (1, 2, 4, 8)


def _load_state_dict(path: Path) -> dict[str, Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not contain a state dict")
    features: dict[str, Tensor] = {}
    for key, value in state.items():
        name = key.removeprefix("features.")
        if name == key and key.startswith("classifier."):
            continue
        features[name] = value
    return features


def _build_features(weights: EncoderWeights) -> nn.Sequential:
    if weights == "imagenet":
        features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
    else:
        features = vgg19(weights=None).features
        if isinstance(weights, Path):
            state = _load_state_dict(weights)
            truncated = {k: v for k, v in state.items() if int(k.split(".")[0]) < _RELU4_1_END}
            features[:_RELU4_1_END].load_state_dict(truncated, strict=True)
    truncated_features: nn.Sequential = features[:_RELU4_1_END]
    return truncated_features


class VGGEncoder(nn.Module):
    """ImageNet-normalising VGG-19 encoder returning ``relu1_1`` to ``relu4_1``.

    Inputs are RGB tensors in ``[0, 1]`` with shape ``(N, 3, H, W)``. Parameters are
    frozen and the module is pinned to evaluation mode.

    Args:
        weights: ``"imagenet"`` for torchvision weights, a path to a VGG-19 state dict,
            or ``None`` for random initialisation.
        reflection_padding: Replace zero padding with reflection padding to suppress
            border artefacts in generated images.
    """

    mean: Tensor
    std: Tensor

    def __init__(
        self, weights: EncoderWeights = "imagenet", *, reflection_padding: bool = True
    ) -> None:
        super().__init__()
        features = _build_features(weights)
        for module in features.modules():
            if isinstance(module, nn.Conv2d) and reflection_padding:
                module.padding_mode = "reflect"
            elif isinstance(module, nn.MaxPool2d):
                module.ceil_mode = True
            elif isinstance(module, nn.ReLU):
                module.inplace = False
        self.slices = nn.ModuleList(features[start:end] for start, end in _SLICE_BOUNDS)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> VGGEncoder:
        """Ignore mode changes; the encoder is always in evaluation mode."""
        return self

    def normalize(self, images: Tensor) -> Tensor:
        """Map ``[0, 1]`` RGB images to ImageNet-normalised inputs."""
        return (images - self.mean) / self.std

    def forward(self, images: Tensor) -> EncoderFeatures:
        """Return activations at ``relu1_1``, ``relu2_1``, ``relu3_1`` and ``relu4_1``."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected (N, 3, H, W) input, got {tuple(images.shape)}")
        h = self.normalize(images)
        outputs: list[Tensor] = []
        for block in self.slices:
            h = block(h)
            outputs.append(h)
        return EncoderFeatures(*outputs)

    def encode(self, images: Tensor) -> Tensor:
        """Return only the ``relu4_1`` bottleneck features."""
        return self.forward(images).relu4_1
