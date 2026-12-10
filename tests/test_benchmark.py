import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

pytest.importorskip("onnxruntime")

from adain.benchmark import (
    BenchmarkResult,
    current_rss_bytes,
    format_markdown,
    main,
    peak_rss_bytes,
    run_benchmark,
    summarize,
    time_callable,
    write_results,
)
from adain.network import StyleTransferNet


def test_summarize_percentiles_and_throughput() -> None:
    stats = summarize([10.0, 20.0, 30.0, 40.0], batch=2)
    assert stats.p50_ms == pytest.approx(25.0)
    assert stats.p95_ms == pytest.approx(38.5)
    assert stats.mean_ms == pytest.approx(25.0)
    assert stats.images_per_s == pytest.approx(80.0)


@pytest.mark.parametrize(("values", "batch"), [([], 1), ([1.0], 0)])
def test_summarize_rejects_bad_input(values: list[float], batch: int) -> None:
    with pytest.raises(ValueError, match=r"no latencies|batch"):
        summarize(values, batch)


def test_time_callable_warms_up_and_times() -> None:
    calls: list[int] = []
    ticks: Iterator[float] = iter([0.0, 0.002, 1.0, 1.005])
    latencies = time_callable(lambda: calls.append(1), warmup=3, runs=2, clock=lambda: next(ticks))
    assert len(calls) == 5
    assert latencies == pytest.approx([2.0, 5.0])
    with pytest.raises(ValueError, match="runs"):
        time_callable(lambda: None, warmup=0, runs=0)


def test_rss_readings_are_positive() -> None:
    current, peak = current_rss_bytes(), peak_rss_bytes()
    assert current > 0
    assert peak >= current


def _result(backend: str, size: int, p50: float) -> BenchmarkResult:
    return BenchmarkResult(backend, size, 1, 2, p50, p50 * 1.2, p50, 1.0, 1000 / p50, 30.0, 60.0)  # type: ignore[arg-type]


def test_markdown_reports_speedup_and_files(tmp_path: Path) -> None:
    results = [_result("pytorch", 256, 40.0), _result("onnxruntime", 256, 20.0)]
    table = format_markdown(results).splitlines()
    assert table[2].endswith("| 1.00x |")
    assert table[3].endswith("| 2.00x |")
    json_path, md_path = write_results(results, tmp_path / "bench")
    assert json.loads(json_path.read_text(encoding="utf-8"))[1]["backend"] == "onnxruntime"
    assert md_path.read_text(encoding="utf-8").count("\n") == 4


def test_run_benchmark_in_process(network: StyleTransferNet, tmp_path: Path) -> None:
    results = run_benchmark(
        network.eval(), sizes=[32], threads=1, warmup=1, runs=2, workdir=tmp_path, isolate=False
    )
    assert [r.backend for r in results] == ["pytorch", "onnxruntime"]
    assert all(r.p50_ms > 0 and r.size == 32 and r.threads == 1 for r in results)
    assert (tmp_path / "adain.onnx").is_file()
    assert (tmp_path / "weights.pt").is_file()


def test_cli_runs_isolated_processes(tmp_path: Path) -> None:
    torch.manual_seed(0)
    out = tmp_path / "bench"
    main(
        [
            "--random-weights",
            "--sizes", "32",
            "--threads", "1",
            "--warmup", "1",
            "--runs", "2",
            "--output-dir", str(out),
        ]
    )  # fmt: skip
    records = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
    assert {r["backend"] for r in records} == {"pytorch", "onnxruntime"}
    assert all(r["peak_mb"] >= 0 and r["model_mb"] >= 0 for r in records)
