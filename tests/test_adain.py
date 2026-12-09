import pytest
import torch

from adain.adain import AdaIN, adaptive_instance_norm, blend, calc_mean_std


def test_calc_mean_std_matches_reference() -> None:
    x = torch.randn(2, 3, 5, 7)
    mean, std = calc_mean_std(x, eps=0.0)
    assert mean.shape == std.shape == (2, 3, 1, 1)
    torch.testing.assert_close(mean, x.mean(dim=(2, 3), keepdim=True))
    torch.testing.assert_close(std, x.std(dim=(2, 3), keepdim=True, unbiased=False))


def test_calc_mean_std_rejects_non_4d() -> None:
    with pytest.raises(ValueError, match="4D"):
        calc_mean_std(torch.randn(3, 4, 4))


def test_adain_transfers_style_statistics() -> None:
    content = torch.randn(4, 8, 16, 16) * 3 + 2
    style = torch.randn(4, 8, 9, 11) * 0.5 - 1
    out = adaptive_instance_norm(content, style)
    assert out.shape == content.shape
    out_mean, out_std = calc_mean_std(out, eps=0.0)
    s_mean, s_std = calc_mean_std(style)
    torch.testing.assert_close(out_mean, s_mean, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_std, s_std, atol=1e-4, rtol=1e-3)


def test_adain_preserves_normalised_content_structure() -> None:
    content = torch.randn(1, 4, 8, 8)
    style = torch.randn(1, 4, 8, 8)
    out = adaptive_instance_norm(content, style)
    c_mean, c_std = calc_mean_std(content)
    o_mean, o_std = calc_mean_std(out)
    torch.testing.assert_close(
        (content - c_mean) / c_std, (out - o_mean) / o_std, atol=1e-4, rtol=1e-4
    )


def test_adain_with_self_is_identity() -> None:
    x = torch.randn(2, 4, 8, 8)
    torch.testing.assert_close(adaptive_instance_norm(x, x), x, atol=1e-5, rtol=1e-4)


def test_adain_broadcasts_single_style() -> None:
    content = torch.randn(3, 4, 8, 8)
    style = torch.randn(1, 4, 6, 6)
    out = adaptive_instance_norm(content, style)
    expected = adaptive_instance_norm(content, style.expand(3, -1, -1, -1))
    torch.testing.assert_close(out, expected)


def test_adain_constant_content_is_finite() -> None:
    out = adaptive_instance_norm(torch.ones(1, 4, 8, 8), torch.randn(1, 4, 8, 8))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("content_shape", "style_shape", "match"),
    [
        ((2, 4, 8, 8), (2, 5, 8, 8), "channel"),
        ((2, 4, 8, 8), (3, 4, 8, 8), "batch"),
        ((4, 8, 8), (4, 8, 8), "4D"),
    ],
)
def test_adain_rejects_mismatched_inputs(
    content_shape: tuple[int, ...], style_shape: tuple[int, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        adaptive_instance_norm(torch.randn(*content_shape), torch.randn(*style_shape))


def test_blend_endpoints() -> None:
    content, stylized = torch.randn(1, 4, 4, 4), torch.randn(1, 4, 4, 4)
    torch.testing.assert_close(blend(content, stylized, 0.0), content)
    torch.testing.assert_close(blend(content, stylized, 1.0), stylized)
    torch.testing.assert_close(blend(content, stylized, 0.5), (content + stylized) / 2)


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_blend_rejects_out_of_range_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        blend(torch.zeros(1), torch.zeros(1), alpha)


def test_adain_module_is_parameter_free() -> None:
    layer = AdaIN(eps=1e-6)
    assert list(layer.parameters()) == []
    assert "eps=1e-06" in repr(layer)
    content = torch.randn(1, 4, 8, 8)
    torch.testing.assert_close(layer(content, torch.randn(1, 4, 8, 8), alpha=0.0), content)
