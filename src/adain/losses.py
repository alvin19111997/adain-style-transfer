"""Training objective for the AdaIN decoder (Huang & Belongie, 2017, Eqs. 11-13)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from adain.adain import calc_mean_std
from adain.vgg_encoder import EncoderFeatures, VGGEncoder


class LossBreakdown(NamedTuple):
    """Weighted total loss and its unweighted components, all scalar float32 tensors."""

    total: Tensor
    content: Tensor
    style: Tensor


def content_loss(generated: Tensor, target: Tensor) -> Tensor:
    """Mean squared error between ``relu4_1`` of the output and the AdaIN target ``t``.

    The target is detached: it is a fixed regression goal, not a path for gradients.

    Args:
        generated: ``f(g(t))`` of shape ``(N, C, H, W)``.
        target: AdaIN output ``t`` of the same shape.

    Returns:
        Scalar float32 loss.
    """
    if generated.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(generated.shape)} vs {tuple(target.shape)}")
    return F.mse_loss(generated.float(), target.detach().float())


def style_loss(generated: Sequence[Tensor], style: Sequence[Tensor], eps: float = 1e-5) -> Tensor:
    """Sum over layers of the MSE between channel-wise means and standard deviations.

    Style features may have batch size 1 and are broadcast across the generated batch.

    Args:
        generated: Per-layer features of the stylised image, each ``(N, C_i, H_i, W_i)``.
        style: Per-layer features of the style image, each ``(N | 1, C_i, H'_i, W'_i)``.
        eps: Variance floor passed to :func:`calc_mean_std`.

    Returns:
        Scalar float32 loss.
    """
    if len(generated) != len(style):
        raise ValueError(f"layer count mismatch: {len(generated)} vs {len(style)}")
    if not generated:
        raise ValueError("at least one layer is required")
    total = torch.zeros((), dtype=torch.float32, device=generated[0].device)
    for gen_feat, style_feat in zip(generated, style, strict=True):
        if gen_feat.shape[1] != style_feat.shape[1]:
            raise ValueError(f"channel mismatch: {gen_feat.shape[1]} vs {style_feat.shape[1]}")
        if style_feat.shape[0] not in (1, gen_feat.shape[0]):
            raise ValueError(f"batch mismatch: {gen_feat.shape[0]} vs {style_feat.shape[0]}")
        g_mean, g_std = calc_mean_std(gen_feat.float(), eps)
        s_mean, s_std = calc_mean_std(style_feat.detach().float(), eps)
        total = total + F.mse_loss(g_mean, s_mean.expand_as(g_mean))
        total = total + F.mse_loss(g_std, s_std.expand_as(g_std))
    return total


class AdaINLoss(nn.Module):
    """Perceptual loss ``L = w_c * L_c + w_s * L_s`` measured in a frozen VGG feature space.

    Losses are always computed in float32 so that statistics stay stable under
    mixed-precision autocast.

    Args:
        encoder: Frozen encoder shared with the transfer network.
        content_weight: Weight ``w_c`` of the content term.
        style_weight: Weight ``w_s`` of the style term.
        eps: Variance floor for the style statistics.
    """

    def __init__(
        self,
        encoder: VGGEncoder,
        *,
        content_weight: float = 1.0,
        style_weight: float = 10.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if content_weight < 0.0 or style_weight < 0.0:
            raise ValueError("loss weights must be non-negative")
        self.encoder = encoder
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.eps = eps

    def forward(
        self, generated: Tensor, target: Tensor, style_features: EncoderFeatures
    ) -> LossBreakdown:
        """Score a decoded batch against its AdaIN target and style features.

        Args:
            generated: Decoder output ``g(t)``, RGB ``(N, 3, H, W)``, unclamped.
            target: AdaIN target ``t`` used to produce ``generated``.
            style_features: Encoder features of the style batch.

        Returns:
            :class:`LossBreakdown` with the weighted total and raw components.
        """
        gen_features = self.encoder(generated)
        l_content = content_loss(gen_features.relu4_1, target)
        l_style = style_loss(gen_features, style_features, self.eps)
        total = self.content_weight * l_content + self.style_weight * l_style
        return LossBreakdown(total=total, content=l_content, style=l_style)

    def extra_repr(self) -> str:
        return f"content_weight={self.content_weight}, style_weight={self.style_weight}"
