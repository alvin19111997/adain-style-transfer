"""CPU latency and memory benchmark: PyTorch FP32 eager vs ONNX Runtime.

Each (backend, size) pair runs in a freshly spawned process so that peak resident memory,
which the OS tracks per process and never lowers, is not shared between measurements.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import multiprocessing
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import torch

from adain.decoder import Decoder
from adain.export_onnx import ServingGraph, build_network, export_onnx, run_session
from adain.inference import load_session
from adain.network import StyleTransferNet
from adain.vgg_encoder import VGGEncoder

logger = logging.getLogger(__name__)

Backend = Literal["pytorch", "onnxruntime"]
BACKENDS: Final[tuple[Backend, ...]] = ("pytorch", "onnxruntime")
_MB: Final[float] = float(2**20)


@dataclass(frozen=True)
class LatencyStats:
    """Summary statistics of per-call latencies."""

    p50_ms: float
    p95_ms: float
    mean_ms: float
    std_ms: float
    images_per_s: float


def summarize(latencies_ms: Sequence[float], batch: int = 1) -> LatencyStats:
    """Reduce raw latencies to percentiles and throughput.

    Raises:
        ValueError: If no latencies are given or ``batch`` is not positive.
    """
    if not latencies_ms:
        raise ValueError("no latencies to summarize")
    if batch < 1:
        raise ValueError("batch must be positive")
    values = np.asarray(latencies_ms, dtype=np.float64)
    mean = float(values.mean())
    return LatencyStats(
        p50_ms=float(np.percentile(values, 50)),
        p95_ms=float(np.percentile(values, 95)),
        mean_ms=mean,
        std_ms=float(values.std()),
        images_per_s=batch * 1000.0 / mean,
    )


def time_callable(
    fn: Callable[[], object],
    *,
    warmup: int,
    runs: int,
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Call ``fn`` ``warmup`` times untimed, then return ``runs`` latencies in milliseconds."""
    if runs < 1:
        raise ValueError("runs must be positive")
    for _ in range(warmup):
        fn()
    latencies = []
    for _ in range(runs):
        start = clock()
        fn()
        latencies.append((clock() - start) * 1000.0)
    return latencies


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_counters() -> _ProcessMemoryCounters:
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = kernel32.GetCurrentProcess()
    ok = kernel32.K32GetProcessMemoryInfo(
        ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb
    )
    if not ok:
        raise OSError(ctypes.get_last_error(), "K32GetProcessMemoryInfo failed")  # type: ignore[attr-defined,unused-ignore]
    return counters


def current_rss_bytes() -> int:
    """Resident set size of this process now."""
    if sys.platform == "win32":
        return int(_windows_counters().WorkingSetSize)
    statm = Path("/proc/self/statm")
    if statm.exists():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return peak_rss_bytes()


def peak_rss_bytes() -> int:
    """Highest resident set size this process has reached."""
    if sys.platform == "win32":
        return int(_windows_counters().PeakWorkingSetSize)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


@dataclass(frozen=True)
class BenchmarkSpec:
    """One measurement: a backend on square inputs of ``size`` pixels."""

    backend: Backend
    size: int
    batch: int
    threads: int
    warmup: int
    runs: int
    weights_path: Path
    onnx_path: Path


@dataclass(frozen=True)
class BenchmarkResult:
    """Latency and memory of one :class:`BenchmarkSpec`.

    ``model_mb`` is the resident memory added by loading the model; ``peak_mb`` is the
    peak resident memory above the post-import baseline, including inference buffers.
    """

    backend: Backend
    size: int
    batch: int
    threads: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    std_ms: float
    images_per_s: float
    model_mb: float
    peak_mb: float


def _load_torch_graph(weights_path: Path) -> ServingGraph:
    with torch.device("meta"):
        network = StyleTransferNet(VGGEncoder(weights=None), Decoder())
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    network.load_state_dict(state, assign=True)
    return ServingGraph(network).eval()


def run_spec(spec: BenchmarkSpec) -> BenchmarkResult:
    """Execute one measurement in the current process."""
    torch.set_num_threads(spec.threads)
    generator = torch.Generator().manual_seed(0)
    content = torch.rand(spec.batch, 3, spec.size, spec.size, generator=generator)
    style = torch.rand(1, 3, spec.size, spec.size, generator=generator)
    baseline = current_rss_bytes()

    infer: Callable[[], object]
    if spec.backend == "pytorch":
        graph = _load_torch_graph(spec.weights_path)
        alpha = torch.tensor([1.0])

        def infer() -> object:
            with torch.inference_mode():
                return graph(content, style, alpha)

    else:
        session = load_session(spec.onnx_path, threads=spec.threads)

        def infer() -> object:
            return run_session(session, content, style, 1.0)

    loaded = current_rss_bytes()
    stats = summarize(time_callable(infer, warmup=spec.warmup, runs=spec.runs), spec.batch)
    peak = peak_rss_bytes()
    return BenchmarkResult(
        backend=spec.backend,
        size=spec.size,
        batch=spec.batch,
        threads=spec.threads,
        **asdict(stats),
        model_mb=max(loaded - baseline, 0) / _MB,
        peak_mb=max(peak - baseline, 0) / _MB,
    )


def _run_isolated(spec: BenchmarkSpec) -> BenchmarkResult:
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
        return executor.submit(run_spec, spec).result()


def run_benchmark(
    network: StyleTransferNet,
    *,
    sizes: Sequence[int],
    batch: int = 1,
    threads: int | None = None,
    warmup: int = 5,
    runs: int = 30,
    backends: Sequence[Backend] = BACKENDS,
    workdir: Path | None = None,
    isolate: bool = True,
) -> list[BenchmarkResult]:
    """Benchmark ``network`` in PyTorch and as an ONNX export with identical weights.

    Args:
        network: Network to measure; exported once to ONNX.
        sizes: Square input sides in pixels.
        batch: Content batch size.
        threads: Intra-op threads for both runtimes; defaults to PyTorch's current setting.
        warmup: Untimed calls before measuring.
        runs: Timed calls per measurement.
        backends: Backends to measure.
        workdir: Directory for the weights and ONNX files; a temporary one if omitted.
        isolate: Run each measurement in its own spawned process.
    """
    threads = threads or torch.get_num_threads()
    with tempfile.TemporaryDirectory() as tmp:
        root = workdir or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        weights_path = root / "weights.pt"
        torch.save(network.state_dict(), weights_path)
        onnx_path = export_onnx(network, root / "adain.onnx")
        results = []
        for size in sizes:
            for backend in backends:
                spec = BenchmarkSpec(
                    backend, size, batch, threads, warmup, runs, weights_path, onnx_path
                )
                result = _run_isolated(spec) if isolate else run_spec(spec)
                logger.info(
                    "%-11s %4dpx p50 %.1f ms peak %.0f MB",
                    backend,
                    size,
                    result.p50_ms,
                    result.peak_mb,
                )
                results.append(result)
    return results


def format_markdown(results: Sequence[BenchmarkResult]) -> str:
    """Render results as a Markdown table with ONNX Runtime speed-up over PyTorch."""
    baseline = {r.size: r.p50_ms for r in results if r.backend == "pytorch"}
    lines = [
        "| backend | size | batch | threads | p50 ms | p95 ms | img/s | model MB | peak MB "
        "| speed-up |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        speedup = f"{baseline[r.size] / r.p50_ms:.2f}x" if r.size in baseline else "-"
        lines.append(
            f"| {r.backend} | {r.size} | {r.batch} | {r.threads} | {r.p50_ms:.1f} "
            f"| {r.p95_ms:.1f} | {r.images_per_s:.2f} | {r.model_mb:.0f} | {r.peak_mb:.0f} "
            f"| {speedup} |"
        )
    return "\n".join(lines)


def write_results(results: Sequence[BenchmarkResult], output_dir: Path) -> tuple[Path, Path]:
    """Write ``benchmark.json`` and ``benchmark.md`` to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark.json"
    md_path = output_dir / "benchmark.md"
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(results) + "\n", encoding="utf-8")
    return json_path, md_path


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime on CPU.")
    parser.add_argument("--decoder", type=Path, help="Trained decoder state_dict.")
    parser.add_argument("--random-weights", action="store_true", help="Skip the VGG download.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmark"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: ``adain-benchmark``."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.random_weights:
        network = StyleTransferNet(VGGEncoder(weights=None), Decoder()).eval()
        if args.decoder is not None:
            state = torch.load(args.decoder, map_location="cpu", weights_only=True)
            network.decoder.load_state_dict(state)
    else:
        network = build_network(args.decoder)
    results = run_benchmark(
        network,
        sizes=args.sizes,
        batch=args.batch,
        threads=args.threads,
        warmup=args.warmup,
        runs=args.runs,
    )
    write_results(results, args.output_dir)
    print(format_markdown(results))
