"""ONNX export of the full stylisation graph with runtime ``alpha`` and numerical parity checks."""

from __future__ import annotations

import argparse
import logging
import os
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import Tensor, nn

from adain.adain import adaptive_instance_norm
from adain.config import get_settings
from adain.network import StyleTransferNet

logger = logging.getLogger(__name__)

DEFAULT_OPSET: Final[int] = 17
INPUT_NAMES: Final[tuple[str, str, str]] = ("content", "style", "alpha")
OUTPUT_NAME: Final[str] = "stylized"
DYNAMIC_AXES: Final[dict[str, dict[int, str]]] = {
    "content": {0: "batch", 2: "content_height", 3: "content_width"},
    "style": {0: "style_batch", 2: "style_height", 3: "style_width"},
    OUTPUT_NAME: {0: "batch", 2: "out_height", 3: "out_width"},
}


class ServingGraph(nn.Module):
    """Inference wrapper: ``alpha`` as a tensor input and output clamped to ``[0, 1]``.

    Taking ``alpha`` as a graph input lets one exported model serve every slider value,
    instead of baking a constant into the graph.
    """

    def __init__(self, network: StyleTransferNet) -> None:
        super().__init__()
        self.network = network

    def forward(self, content: Tensor, style: Tensor, alpha: Tensor) -> Tensor:
        """Map ``(N,3,H,W)`` content, ``(N|1,3,H',W')`` style and ``(1,)`` alpha to RGB."""
        encoder = self.network.encoder
        content_feat = encoder.encode(content)
        style_feat = encoder.encode(style)
        target = adaptive_instance_norm(content_feat, style_feat, self.network.adain.eps)
        weight = alpha.clamp(0.0, 1.0).reshape(1, 1, 1, 1)
        blended = weight * target + (1.0 - weight) * content_feat
        out: Tensor = self.network.decoder(blended).clamp(0.0, 1.0)
        return out


def _sample_inputs(height: int, width: int, batch: int = 1) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(0)
    content = torch.rand(batch, 3, height, width, generator=generator)
    style = torch.rand(1, 3, height, width, generator=generator)
    return content, style, torch.tensor([1.0])


def export_onnx(
    network: StyleTransferNet,
    path: Path,
    *,
    opset: int = DEFAULT_OPSET,
    sample_size: int = 256,
) -> Path:
    """Export ``network`` as a single ONNX graph with dynamic batch and spatial axes.

    The file is written atomically and validated with ``onnx.checker``.
    """
    graph = ServingGraph(network).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Converting a tensor to a Python boolean")
        torch.onnx.export(
            graph,
            _sample_inputs(sample_size, sample_size),
            str(tmp),
            input_names=list(INPUT_NAMES),
            output_names=[OUTPUT_NAME],
            dynamic_axes=DYNAMIC_AXES,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    onnx.checker.check_model(str(tmp), full_check=True)
    os.replace(tmp, path)
    logger.info("exported %s (%.1f MB)", path, path.stat().st_size / 2**20)
    return path


def load_session(path: Path, *, threads: int | None = None) -> Any:
    """Create an ONNX Runtime CPU session with all graph optimisations enabled."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads is not None:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_session(session: Any, content: Tensor, style: Tensor, alpha: float) -> np.ndarray:
    """Run an exported graph on CPU tensors and return the ``float32`` output array."""
    feeds = {
        "content": content.numpy().astype(np.float32, copy=False),
        "style": style.numpy().astype(np.float32, copy=False),
        "alpha": np.array([alpha], dtype=np.float32),
    }
    outputs = session.run([OUTPUT_NAME], feeds)
    result: np.ndarray = outputs[0]
    return result


def verify_onnx(
    network: StyleTransferNet,
    path: Path,
    *,
    sizes: Sequence[tuple[int, int]] = ((256, 256), (320, 192)),
    alphas: Sequence[float] = (0.0, 0.5, 1.0),
    atol: float = 1e-4,
) -> float:
    """Compare ONNX Runtime with PyTorch over several shapes and alphas.

    Returns:
        The largest absolute difference observed.

    Raises:
        AssertionError: If any difference exceeds ``atol``.
    """
    graph = ServingGraph(network).eval()
    session = load_session(path)
    worst = 0.0
    for height, width in sizes:
        content, style, _ = _sample_inputs(height, width, batch=2)
        for alpha in alphas:
            with torch.inference_mode():
                expected = graph(content, style, torch.tensor([alpha])).numpy()
            actual = run_session(session, content, style, alpha)
            if actual.shape != expected.shape:
                raise AssertionError(f"shape mismatch {actual.shape} vs {expected.shape}")
            worst = max(worst, float(np.abs(actual - expected).max()))
    if worst > atol:
        raise AssertionError(f"ONNX Runtime differs from PyTorch by {worst:.2e} > {atol:.0e}")
    logger.info("parity ok: max abs diff %.2e over %d shapes", worst, len(sizes))
    return worst


def build_network(decoder_path: Path | None) -> StyleTransferNet:
    """Build the configured network and load trained decoder weights if given."""
    settings = get_settings()
    network = StyleTransferNet.from_config(settings.model, settings.paths)
    if decoder_path is None:
        logger.warning("no decoder weights given: exporting an untrained decoder")
    else:
        state = torch.load(decoder_path, map_location="cpu", weights_only=True)
        network.decoder.load_state_dict(state)
    return network.eval()


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the AdaIN network to ONNX.")
    parser.add_argument("--decoder", type=Path, help="Trained decoder state_dict.")
    parser.add_argument("--output", type=Path, help="Destination (default: artifacts/adain.onnx).")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: ``adain-export``."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    network = build_network(args.decoder)
    path = export_onnx(network, args.output or get_settings().paths.onnx_model, opset=args.opset)
    if not args.skip_verify:
        verify_onnx(network, path)
