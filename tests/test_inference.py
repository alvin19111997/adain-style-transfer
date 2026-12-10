import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from adain.inference import (  # noqa: E402
    ImageTooLargeError,
    InvalidImageError,
    StylizerEngine,
    decode_image,
    encode_png,
    fit_within,
    load_session,
    preserve_color,
    to_array,
    to_image,
)
from adain.schemas import StyleTransferParams  # noqa: E402


def _png(size: tuple[int, int], color: tuple[int, ...] = (200, 40, 40), mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _noise_png(size: tuple[int, int], seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_converts_to_rgb() -> None:
    image = decode_image(_png((30, 20), (0, 0, 255, 128), mode="RGBA"), max_pixels=10_000)
    assert image.mode == "RGB"
    assert image.size == (30, 20)


def test_decode_applies_exif_orientation() -> None:
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (40, 20), (10, 20, 30)).save(buffer, format="JPEG", exif=exif)
    assert decode_image(buffer.getvalue(), max_pixels=10_000).size == (20, 40)


def test_decode_rejects_invalid_and_oversized() -> None:
    with pytest.raises(InvalidImageError):
        decode_image(b"definitely not an image", max_pixels=10_000)
    with pytest.raises(ImageTooLargeError, match="limit"):
        decode_image(_png((200, 100)), max_pixels=10_000)


@pytest.mark.parametrize(
    ("size", "max_side", "expected"),
    [((1000, 600), 512, (512, 304)), ((100, 50), 512, (96, 48)), ((64, 64), 512, (64, 64))],
)
def test_fit_within_bounds_and_multiples_of_eight(
    size: tuple[int, int], max_side: int, expected: tuple[int, int]
) -> None:
    assert fit_within(Image.new("RGB", size), max_side).size == expected


def test_array_round_trip_is_lossless() -> None:
    image = Image.open(io.BytesIO(_noise_png((24, 16), seed=3))).convert("RGB")
    array = to_array(image)
    assert array.shape == (1, 3, 16, 24)
    assert array.dtype == np.float32
    assert np.array_equal(np.asarray(to_image(array)), np.asarray(image))


def test_preserve_color_keeps_luma_and_content_chroma() -> None:
    stylized = Image.new("RGB", (16, 16), (40, 200, 90))
    content = Image.new("RGB", (16, 16), (200, 60, 60))
    result = np.asarray(preserve_color(stylized, content).convert("YCbCr"), dtype=np.int16)
    luma = np.asarray(stylized.convert("YCbCr"), dtype=np.int16)[..., 0]
    chroma = np.asarray(content.convert("YCbCr"), dtype=np.int16)[..., 1:]
    assert np.abs(result[..., 0] - luma).max() <= 2
    assert np.abs(result[..., 1:] - chroma).max() <= 2


def test_engine_stylizes_to_png(onnx_model: Path) -> None:
    engine = StylizerEngine.from_path(onnx_model, threads=1)
    content, style = _noise_png((100, 60), 1), _noise_png((48, 48), 2)
    strong = engine.stylize(content, style, StyleTransferParams(alpha=1.0, max_side=64))
    weak = engine.stylize(content, style, StyleTransferParams(alpha=0.0, max_side=64))
    image = Image.open(io.BytesIO(strong.png))
    assert image.format == "PNG"
    assert (strong.width, strong.height) == image.size == (64, 32)
    assert strong.latency_ms > 0
    assert Image.open(io.BytesIO(weak.png)).size == (64, 32)


class _RecordingSession:
    def __init__(self) -> None:
        self.feeds: dict[str, np.ndarray] = {}

    def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds = feeds
        content = feeds["content"]
        return [np.full_like(content, float(feeds["alpha"][0]))]


def test_engine_forwards_alpha_and_resized_arrays() -> None:
    session = _RecordingSession()
    engine = StylizerEngine(session)
    result = engine.stylize(
        _noise_png((200, 100), 5),
        _noise_png((90, 90), 6),
        StyleTransferParams(alpha=0.4, max_side=64),
    )
    assert session.feeds["alpha"].tolist() == pytest.approx([0.4])
    assert session.feeds["content"].shape == (1, 3, 32, 64)
    assert session.feeds["style"].shape == (1, 3, 64, 64)
    assert session.feeds["content"].dtype == np.float32
    pixel = Image.open(io.BytesIO(result.png)).getpixel((0, 0))
    assert pixel == (102, 102, 102)


def test_engine_preserve_color_changes_output(onnx_model: Path) -> None:
    engine = StylizerEngine.from_path(onnx_model, threads=1)
    content, style = _noise_png((64, 64), 4), _png((32, 32), (20, 200, 20))
    plain = engine.stylize(content, style, StyleTransferParams(max_side=64))
    kept = engine.stylize(content, style, StyleTransferParams(max_side=64, preserve_color=True))
    assert plain.png != kept.png


def test_engine_rejects_oversized_upload(onnx_model: Path) -> None:
    engine = StylizerEngine.from_path(onnx_model, max_pixels=1_000)
    with pytest.raises(ImageTooLargeError):
        engine.stylize(_png((64, 64)), _png((8, 8)), StyleTransferParams(max_side=64))


def test_load_session_rejects_wrong_signature(tmp_path: Path) -> None:
    helper = onnx.helper
    node = helper.make_node("Identity", ["x"], ["y"])
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(
        [node],
        "g",
        [tensor("x", onnx.TensorProto.FLOAT, [1])],
        [tensor("y", onnx.TensorProto.FLOAT, [1])],
    )
    path = tmp_path / "wrong.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    with pytest.raises(ValueError, match="unexpected model signature"):
        load_session(path)


def test_encode_png_round_trip() -> None:
    image = Image.new("RGB", (9, 7), (1, 2, 3))
    assert Image.open(io.BytesIO(encode_png(image))).size == (9, 7)


def test_serving_modules_do_not_import_torch() -> None:
    code = (
        "import sys, adain.app, adain.inference; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "assert 'torchvision' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
