import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_space", ROOT / "scripts" / "build_space.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for relative in (*_load().FILES, "deploy/space/README.md"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, root / relative)
    (root / "artifacts").mkdir()
    (root / "artifacts/adain.onnx").write_bytes(b"onnx")
    return root


def test_space_contains_the_static_app(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "space"
    written = {p.relative_to(out).as_posix() for p in _load().build_space(repo, out)}
    assert written == {
        ".gitattributes",
        "README.md",
        "adain.onnx",
        "brushstroke.js",
        "examples/dog.jpg",
        "examples/starry_night.jpg",
        "index.html",
    }
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n")
    assert "sdk: static" in readme
    assert "app_file: index.html" in readme
    assert "*.onnx filter=lfs" in (out / ".gitattributes").read_text(encoding="utf-8")


def test_space_is_rebuilt_from_scratch(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "space"
    (out / "stale").mkdir(parents=True)
    (out / "stale/old.txt").write_text("x")
    _load().build_space(repo, out)
    assert not (out / "stale").exists()


def test_missing_model_is_reported(repo: Path, tmp_path: Path) -> None:
    (repo / "artifacts/adain.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="adain-export"):
        _load().build_space(repo, tmp_path / "space")


def test_missing_app_file_is_reported(repo: Path, tmp_path: Path) -> None:
    (repo / "web/brushstroke.js").unlink()
    with pytest.raises(FileNotFoundError, match=r"brushstroke\.js"):
        _load().build_space(repo, tmp_path / "space")
