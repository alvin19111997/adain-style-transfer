from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from adain.decoder import Decoder  # noqa: E402
from adain.export_onnx import (  # noqa: E402
    DYNAMIC_AXES,
    INPUT_NAMES,
    OUTPUT_NAME,
    ServingGraph,
    export_onnx,
    load_session,
    main,
    run_session,
    verify_onnx,
)
from adain.network import StyleTransferNet  # noqa: E402
from adain.train import FINAL_DECODER  # noqa: E402
from adain.vgg_encoder import VGGEncoder  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[StyleTransferNet, Path]:
    torch.manual_seed(0)
    network = StyleTransferNet(VGGEncoder(weights=None), Decoder()).eval()
    path = tmp_path_factory.mktemp("onnx") / "adain.onnx"
    export_onnx(network, path, sample_size=64)
    return network, path


def test_export_writes_valid_model_atomically(exported: tuple[StyleTransferNet, Path]) -> None:
    _, path = exported
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    assert [i.name for i in model.graph.input] == list(INPUT_NAMES)
    assert [o.name for o in model.graph.output] == [OUTPUT_NAME]
    assert not list(path.parent.glob("*.tmp"))


def test_export_declares_dynamic_axes(exported: tuple[StyleTransferNet, Path]) -> None:
    session = load_session(exported[1])
    shapes = {i.name: i.shape for i in session.get_inputs()}
    assert shapes["content"] == ["batch", 3, "content_height", "content_width"]
    assert shapes["style"] == ["style_batch", 3, "style_height", "style_width"]
    assert shapes["alpha"] == [1]
    assert set(DYNAMIC_AXES) == {"content", "style", OUTPUT_NAME}


def test_parity_across_shapes_and_alphas(exported: tuple[StyleTransferNet, Path]) -> None:
    network, path = exported
    worst = verify_onnx(network, path, sizes=((64, 64), (80, 48)), atol=1e-4)
    assert worst < 1e-4


def test_verify_detects_mismatched_weights(exported: tuple[StyleTransferNet, Path]) -> None:
    network, path = exported
    torch.manual_seed(123)
    other = StyleTransferNet(network.encoder, Decoder()).eval()
    with pytest.raises(AssertionError, match="differs from PyTorch"):
        verify_onnx(other, path, sizes=((32, 32),), alphas=(1.0,))


def test_runtime_alpha_and_clamped_output(exported: tuple[StyleTransferNet, Path]) -> None:
    network, path = exported
    session = load_session(path, threads=1)
    content = torch.rand(1, 3, 48, 64)
    style = torch.rand(1, 3, 32, 32)
    zero = run_session(session, content, style, 0.0)
    one = run_session(session, content, style, 1.0)
    assert zero.shape == (1, 3, 48, 64)
    assert not np.allclose(zero, one)
    assert zero.min() >= 0.0
    assert one.max() <= 1.0
    with torch.inference_mode():
        reconstruction = network.decoder(network.encoder.encode(content)).clamp(0, 1)
    np.testing.assert_allclose(zero, reconstruction.numpy(), atol=1e-4)
    np.testing.assert_allclose(
        run_session(session, content, style, 2.0), one, atol=1e-6, err_msg="alpha not clamped"
    )


def test_serving_graph_broadcasts_single_style(network: StyleTransferNet) -> None:
    graph = ServingGraph(network).eval()
    with torch.inference_mode():
        out = graph(torch.rand(3, 3, 32, 32), torch.rand(1, 3, 40, 24), torch.tensor([0.5]))
    assert out.shape == (3, 3, 32, 32)


def test_cli_exports_trained_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADAIN_MODEL__PRETRAINED_ENCODER", "false")
    decoder = Decoder()
    decoder_path = tmp_path / FINAL_DECODER
    torch.save(decoder.state_dict(), decoder_path)
    output = tmp_path / "model.onnx"
    main(["--decoder", str(decoder_path), "--output", str(output)])
    assert output.is_file()
    model = onnx.load(str(output))
    initializers = {t.name: t for t in model.graph.initializer}
    first_conv = next(n for n in initializers if n.startswith("network.decoder.net.0.weight"))
    np.testing.assert_allclose(
        onnx.numpy_helper.to_array(initializers[first_conv]),
        decoder.net[0].weight.detach().numpy(),
    )
