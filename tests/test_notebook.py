import ast
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_train.ipynb"


@pytest.fixture(scope="module")
def code_cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def _strip_magics(source: str) -> str:
    return "\n".join(
        "pass" if line.lstrip().startswith("!") else line for line in source.splitlines()
    )


def test_code_cells_are_valid_python(code_cells: list[str]) -> None:
    for index, source in enumerate(code_cells):
        try:
            ast.parse(_strip_magics(source))
        except SyntaxError as exc:
            pytest.fail(f"code cell {index} does not parse: {exc}")


def test_notebook_runs_the_package_entry_points(code_cells: list[str]) -> None:
    joined = "\n".join(code_cells)
    assert "!adain-train --max-iterations {TRAIN_ITERATIONS} --resume" in joined
    assert "!adain-ablate {ablate_args}" in joined
    assert "--eval-content-dir" in joined
    assert "--eval-style-dir" in joined
    assert 'sys.path.insert(0, str(REPO_DIR / "src"))' in joined
    assert "adain_results.zip" in joined


def test_notebook_has_no_outputs_or_embedded_secrets() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in notebook["cells"] if c["cell_type"] == "code")
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "ghp_" not in text
    assert "github_pat_" not in text


def test_package_imports_follow_the_install_cell(code_cells: list[str]) -> None:
    install = next(i for i, src in enumerate(code_cells) if "pip install" in src)
    importing = [i for i, src in enumerate(code_cells) if "from adain" in src]
    assert importing
    assert min(importing) > install
    assert "sys.path.insert" in code_cells[install]


def test_held_out_style_split_excludes_training_images(code_cells: list[str]) -> None:
    joined = "\n".join(code_cells)
    assert "exclude=train_style" in joined
    assert "overlapping_images" in joined
