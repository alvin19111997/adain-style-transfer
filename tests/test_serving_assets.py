import importlib.util
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _load_exporter() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "export_serve_requirements", ROOT / "scripts" / "export_serve_requirements.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_serve_requirements_match_lock() -> None:
    exporter = _load_exporter()
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    expected = exporter.render(lock)
    assert (ROOT / "requirements" / "serve.txt").read_text(encoding="utf-8") == expected


def test_serve_requirements_are_torch_free_and_complete() -> None:
    text = (ROOT / "requirements" / "serve.txt").read_text(encoding="utf-8")
    names = {line.split("==")[0] for line in text.splitlines() if line and not line.startswith("#")}
    assert not names & {"torch", "torchvision", "onnx"}
    assert {"fastapi", "uvicorn", "python-multipart", "onnxruntime", "pillow"} <= names


def test_dockerfile_is_production_shaped() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile
    assert "requirements/serve.txt" in dockerfile
    assert "pip install --no-deps" in dockerfile
    assert "USER user" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "adain.app:create_app --factory" in dockerfile


def test_dockerignore_keeps_context_small() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {".venv", ".git", "data", "checkpoints", "tests"} <= set(ignored)
    assert "!artifacts/adain.onnx" in ignored


def test_ui_is_packaged_and_uses_relative_urls() -> None:
    html = (ROOT / "src" / "adain" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'type="range" id="alpha"' in html
    assert 'name="viewport"' in html
    assert 'fetch("api/stylize"' in html
    assert 'fetch("health")' in html
