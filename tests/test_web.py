import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from adain.inference import fit_within

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def test_page_loads_engine_model_and_pinned_runtime() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'import { Stylizer } from "./brushstroke.js"' in html
    assert 'Stylizer.load(ort, "adain.onnx"' in html
    script = re.search(
        r'<script src="https://cdn\.jsdelivr\.net/npm/onnxruntime-web@([\d.]+)'
        r'/dist/ort\.wasm\.min\.js" integrity="sha384-[A-Za-z0-9+/=]+"',
        html,
    )
    assert script is not None
    assert f"onnxruntime-web@{script.group(1)}/dist/" in html.split('const ORT_DIST = "')[1]
    for hook in ('id="example"', 'id="example-inline"', 'type="range" id="alpha"', 'id="compare"'):
        assert hook in html
    assert "api/stylize" not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_fit_size_matches_server_resizing(tmp_path: Path) -> None:
    cases = [
        (4032, 3024, 512),
        (500, 300, 384),
        (300, 500, 1024),
        (7, 7, 256),
        (1000, 999, 256),
        (17, 4000, 512),
    ]
    script = tmp_path / "fit.mjs"
    script.write_text(
        f'import {{ fitSize }} from "{(WEB / "brushstroke.js").as_uri()}";\n'
        f"console.log(JSON.stringify({json.dumps(cases)}.map(([w, h, m]) => fitSize(w, h, m))));\n"
    )
    result = subprocess.run(["node", str(script)], check=True, capture_output=True, text=True)
    sizes = json.loads(result.stdout)
    for (width, height, max_side), size in zip(cases, sizes, strict=True):
        expected = fit_within(Image.new("RGB", (width, height)), max_side).size
        assert (size["width"], size["height"]) == expected
