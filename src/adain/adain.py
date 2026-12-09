"""Adaptive Instance Normalization (Huang & Belongie, 2017, Eq. 8)."""

from __future__ import annotations

from torch import Tensor, nn


def calc_mean_std(features: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Compute per-sample, per-channel spatial mean and standard deviation.

    Args:
        features: Tensor of shape ``(N, C, H, W)``.
        eps: Variance floor for numerical stability.

    Returns:
        ``(mean, std)``, each of shape ``(N, C, 1, 1)``.
    """
    if features.ndim != 4:
        raise ValueError(f"expected 4D features, got {features.ndim}D")
    n, c = features.shape[:2]
    flat = features.reshape(n, c, -1)
    mean = flat.mean(dim=2).reshape(n, c, 1, 1)
    std = (flat.var(dim=2, unbiased=False) + eps).sqrt().reshape(n, c, 1, 1)
    return mean, std


def adaptive_instance_norm(content: Tensor, style: Tensor, eps: float = 1e-5) -> Tensor:
    """Re-normalise content features to the channel-wise statistics of style features.

    ``AdaIN(x, y) = sigma(y) * (x - mu(x)) / sigma(x) + mu(y)``

    Args:
        content: Content features ``(N, C, H, W)``.
        style: Style features ``(N, C, H', W')`` or ``(1, C, H', W')`` for broadcasting.
        eps: Variance floor.

    Returns:
        Stylised features with the shape of ``content``.
    """
    if content.ndim != 4 or style.ndim != 4:
        raise ValueError("content and style must be 4D tensors")
    if content.shape[1] != style.shape[1]:
        raise ValueError(f"channel mismatch: {content.shape[1]} vs {style.shape[1]}")
    if style.shape[0] not in (1, content.shape[0]):
        raise ValueError(f"batch mismatch: {content.shape[0]} vs {style.shape[0]}")
    c_mean, c_std = calc_mean_std(content, eps)
    s_mean, s_std = calc_mean_std(style, eps)
    return s_std * (content - c_mean) / c_std + s_mean


def blend(content: Tensor, stylized: Tensor, alpha: float) -> Tensor:
    """Linearly interpolate between content and AdaIN features in feature space.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return alpha * stylized + (1.0 - alpha) * content


class AdaIN(nn.Module):
    """Parameter-free AdaIN layer with optional content-style interpolation."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, content: Tensor, style: Tensor, alpha: float = 1.0) -> Tensor:
        """Return ``alpha * AdaIN(content, style) + (1 - alpha) * content``."""
        return blend(content, adaptive_instance_norm(content, style, self.eps), alpha)

    def extra_repr(self) -> str:
        return f"eps={self.eps}"
