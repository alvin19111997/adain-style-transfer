import pytest
import torch

from adain.losses import AdaINLoss
from adain.network import StyleTransferNet


def _step_loss(network: StyleTransferNet, criterion: AdaINLoss) -> torch.Tensor:
    content, style = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    feats = network.transfer(content, style)
    total: torch.Tensor = criterion(
        network.decoder(feats.target), feats.target, feats.style_features
    ).total
    return total


@pytest.mark.parametrize(("content_weight", "style_weight"), [(1.0, 0.0), (0.0, 1.0), (1.0, 10.0)])
def test_each_loss_term_reaches_every_decoder_parameter(
    network: StyleTransferNet, content_weight: float, style_weight: float
) -> None:
    criterion = AdaINLoss(network.encoder, content_weight=content_weight, style_weight=style_weight)
    _step_loss(network, criterion).backward()
    for name, param in network.decoder.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name


def test_encoder_receives_no_gradients(network: StyleTransferNet) -> None:
    _step_loss(network, AdaINLoss(network.encoder)).backward()
    assert all(p.grad is None for p in network.encoder.parameters())
    assert not any(p.requires_grad for p in network.encoder.parameters())


def test_target_is_not_differentiable_path(network: StyleTransferNet) -> None:
    feats = network.transfer(torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32))
    assert not feats.target.requires_grad
    assert not any(f.requires_grad for f in feats.style_features)


def test_optimizer_steps_reduce_loss_on_fixed_batch(network: StyleTransferNet) -> None:
    torch.manual_seed(0)
    content, style = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    criterion = AdaINLoss(network.encoder)
    optimizer = torch.optim.Adam(network.decoder.parameters(), lr=1e-3)
    with torch.no_grad():
        feats = network.transfer(content, style)
    losses: list[float] = []
    for _ in range(15):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(network.decoder(feats.target), feats.target, feats.style_features).total
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_encoder_weights_unchanged_after_training_step(network: StyleTransferNet) -> None:
    before = {k: v.clone() for k, v in network.encoder.state_dict().items()}
    optimizer = torch.optim.Adam(network.decoder.parameters(), lr=1e-2)
    _step_loss(network, AdaINLoss(network.encoder)).backward()
    optimizer.step()
    for key, value in network.encoder.state_dict().items():
        torch.testing.assert_close(value, before[key])
