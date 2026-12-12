"""Assemble the static Hugging Face Space that runs the model in the browser.

Usage: ``uv run python scripts/build_space.py [--output dist/space]``.

The Space holds the in-browser app (``web/``), the exported model, the example images and
``deploy/space/README.md`` (with the Space front matter) as its ``README.md``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
FILES: Final[dict[str, str]] = {
    "web/index.html": "index.html",
    "web/brushstroke.js": "brushstroke.js",
    "src/adain/static/examples/dog.jpg": "examples/dog.jpg",
    "src/adain/static/examples/starry_night.jpg": "examples/starry_night.jpg",
}
MODEL: Final[str] = "artifacts/adain.onnx"
SPACE_README: Final[str] = "deploy/space/README.md"
GITATTRIBUTES: Final[str] = "*.onnx filter=lfs diff=lfs merge=lfs -text\n"


def build_space(root: Path, output: Path) -> list[Path]:
    """Write the Space files to ``output`` (replacing it) and return them, sorted.

    Raises:
        FileNotFoundError: If the exported model or an app file is missing.
    """
    if not (root / MODEL).is_file():
        raise FileNotFoundError(
            f"{MODEL} not found: run `uv run adain-export --decoder <decoder.pth>` first"
        )
    if output.exists():
        shutil.rmtree(output)
    for source, target in {**FILES, MODEL: "adain.onnx", SPACE_README: "README.md"}.items():
        if not (root / source).is_file():
            raise FileNotFoundError(f"missing file: {source}")
        (output / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / source, output / target)
    (output / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    return sorted(p for p in output.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "space")
    args = parser.parse_args(argv)
    try:
        written = build_space(ROOT, args.output)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    size = sum(p.stat().st_size for p in written)
    print(f"wrote {len(written)} files ({size / 1e6:.1f} MB) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
