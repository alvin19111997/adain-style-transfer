import pytest
import torch

from adain.losses import AdaINLoss, LossBreakdown, content_loss, style_loss
from adain.network import StyleTransferNet
from adain.vgg_encoder import VGGEncoder


def _features(batch: int, size: int = 16) -> list[torch.Tensor]:
    return [torch.randn(batch, c, size, size) for c in (8, 16)]


def test_content_loss_zero_for_identical() -> None:
    x = torch.randn(2, 8, 4, 4)
    assert content_loss(x, x.clone()).item() == 0.0
    assert content_loss(x, x + 1.0).item() == pytest.approx(1.0)


def test_content_loss_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        content_loss(torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 5))


def test_content_loss_does_not_backprop_into_target() -> None:
    gen = torch.randn(1, 8, 4, 4, requires_grad=True)
    target = torch.randn(1, 8, 4, 4, requires_grad=True)
    content_loss(gen, target).backward()
    assert gen.grad is not None
    assert target.grad is None


def test_style_loss_zero_for_identical_features() -> None:
    feats = _features(2)
    assert style_loss(feats, [f.clone() for f in feats]).item() == pytest.approx(0.0, abs=1e-6)


def test_style_loss_is_invariant_to_spatial_permutation() -> None:
    feats = _features(2)
    perm = torch.randperm(16 * 16)
    shuffled = [f.flatten(2)[..., perm].reshape_as(f) for f in feats]
    assert style_loss(feats, shuffled).item() == pytest.approx(0.0, abs=1e-5)


def test_style_loss_ignores_spatial_size() -> None:
    gen = [torch.full((1, 4, 8, 8), 2.0)]
    style = [torch.full((1, 4, 32, 16), 2.0)]
    assert style_loss(gen, style).item() == pytest.approx(0.0, abs=1e-6)


def test_style_loss_mean_and_std_terms() -> None:
    base = torch.randn(1, 4, 16, 16)
    shifted = style_loss([base], [base + 3.0]).item()
    scaled = style_loss([base], [base * 2.0]).item()
    assert shifted == pytest.approx(9.0, rel=1e-4)
    assert scaled > 0.0


def test_style_loss_broadcasts_single_style() -> None:
    gen = _features(4)
    style = [f[:1] for f in gen]
    expected = style_loss(gen, [f[:1].expand_as(g) for f, g in zip(style, gen, strict=True)])
    torch.testing.assert_close(style_loss(gen, style), expected)


@pytest.mark.parametrize(
    ("gen", "style", "match"),
    [
        ([torch.randn(1, 4, 4, 4)], [], "layer count"),
        ([], [], "at least one"),
        ([torch.randn(1, 4, 4, 4)], [torch.randn(1, 8, 4, 4)], "channel"),
        ([torch.randn(2, 4, 4, 4)], [torch.randn(3, 4, 4, 4)], "batch"),
    ],
)
def test_style_loss_validates_inputs(
    gen: list[torch.Tensor], style: list[torch.Tensor], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        style_loss(gen, style)


def test_losses_are_float32_for_low_precision_inputs() -> None:
    gen = [f.to(torch.bfloat16) for f in _features(1)]
    assert style_loss(gen, gen).dtype == torch.float32
    assert content_loss(gen[0], gen[0]).dtype == torch.float32


def test_adain_loss_rejects_negative_weights(encoder: VGGEncoder) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        AdaINLoss(encoder, style_weight=-1.0)


def test_adain_loss_combines_weighted_terms(network: StyleTransferNet) -> None:
    criterion = AdaINLoss(network.encoder, content_weight=2.0, style_weight=5.0)
    content, style = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    feats = network.transfer(content, style)
    out = criterion(network.decoder(feats.target), feats.target, feats.style_features)
    assert isinstance(out, LossBreakdown)
    assert all(t.ndim == 0 and torch.isfinite(t) for t in out)
    torch.testing.assert_close(out.total, 2.0 * out.content + 5.0 * out.style)
    assert "style_weight=5.0" in repr(criterion)
