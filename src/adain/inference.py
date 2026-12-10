"""Torch-free inference: image decoding, ONNX Runtime execution and PNG encoding.

Nothing in this module imports PyTorch, so the serving image only needs NumPy, Pillow
and ONNX Runtime.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from adain.schemas import StyleTransferParams

INPUT_NAMES: Final[tuple[str, str, str]] = ("content", "style", "alpha")
OUTPUT_NAME: Final[str] = "stylized"
SIZE_MULTIPLE: Final[int] = 8


class InvalidImageError(ValueError):
    """Raised when uploaded bytes are not a decodable image."""


class ImageTooLargeError(ValueError):
    """Raised when an image exceeds the configured pixel budget."""


def load_session(path: Path, *, threads: int | None = None) -> Any:
    """Create an ONNX Runtime CPU session with all graph optimisations enabled.

    Raises:
        ValueError: If the model does not expose the expected inputs and output.
    """
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads is not None:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inputs = tuple(i.name for i in session.get_inputs())
    outputs = tuple(o.name for o in session.get_outputs())
    if inputs != INPUT_NAMES or outputs != (OUTPUT_NAME,):
        raise ValueError(f"unexpected model signature: inputs={inputs}, outputs={outputs}")
    return session


def run_onnx(session: Any, content: np.ndarray, style: np.ndarray, alpha: float) -> np.ndarray:
    """Run the exported graph on ``(N,3,H,W)`` float arrays in ``[0, 1]``."""
    feeds = {
        "content": np.ascontiguousarray(content, dtype=np.float32),
        "style": np.ascontiguousarray(style, dtype=np.float32),
        "alpha": np.array([alpha], dtype=np.float32),
    }
    result: np.ndarray = session.run([OUTPUT_NAME], feeds)[0]
    return result


def decode_image(data: bytes, *, max_pixels: int) -> Image.Image:
    """Decode bytes to an upright RGB image, checking the pixel budget before decoding.

    Raises:
        InvalidImageError: If the bytes are not a supported image.
        ImageTooLargeError: If width times height exceeds ``max_pixels``.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > max_pixels:
                raise ImageTooLargeError(
                    f"image is {image.width}x{image.height}; limit is {max_pixels} pixels"
                )
            upright = ImageOps.exif_transpose(image)
            return upright.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(str(exc)) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError("file is not a readable image") from exc


def fit_within(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale so the longest side is at most ``max_side``, with sides divisible by 8.

    The decoder upsamples by 8, so sides that are multiples of 8 make the output exactly
    the size of the (resized) input.
    """
    scale = min(1.0, max_side / max(image.size))
    width, height = (
        max(SIZE_MULTIPLE, round(side * scale) // SIZE_MULTIPLE * SIZE_MULTIPLE)
        for side in image.size
    )
    if (width, height) == image.size:
        return image
    return image.resize((width, height), Image.Resampling.LANCZOS)


def to_array(image: Image.Image) -> np.ndarray:
    """Convert an RGB image to a ``(1, 3, H, W)`` float32 array in ``[0, 1]``."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array.transpose(2, 0, 1)[None]


def to_image(array: np.ndarray) -> Image.Image:
    """Convert a ``(1, 3, H, W)`` array in ``[0, 1]`` to an RGB image."""
    pixels = np.clip(array[0].transpose(1, 2, 0), 0.0, 1.0)
    return Image.fromarray(np.rint(pixels * 255.0).astype(np.uint8), mode="RGB")


def preserve_color(stylized: Image.Image, content: Image.Image) -> Image.Image:
    """Keep the stylised luminance and take chrominance from the content image."""
    luma = stylized.convert("YCbCr").getchannel("Y")
    _, cb, cr = content.resize(stylized.size, Image.Resampling.BICUBIC).convert("YCbCr").split()
    return Image.merge("YCbCr", (luma, cb, cr)).convert("RGB")


def encode_png(image: Image.Image) -> bytes:
    """Encode an image as PNG bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


@dataclass(frozen=True)
class StylizedImage:
    """Encoded result of one stylisation."""

    png: bytes
    width: int
    height: int
    latency_ms: float


class StylizerEngine:
    """Stateless stylisation service around one ONNX Runtime session.

    ONNX Runtime sessions are safe to call from several threads, so one engine serves all
    requests; callers bound concurrency themselves.

    Args:
        session: Session created by :func:`load_session`.
        max_pixels: Largest accepted upload, in pixels, checked before decoding.
    """

    def __init__(self, session: Any, *, max_pixels: int = 40_000_000) -> None:
        self.session = session
        self.max_pixels = max_pixels

    @classmethod
    def from_path(
        cls, path: Path, *, threads: int | None = None, max_pixels: int = 40_000_000
    ) -> StylizerEngine:
        """Load the exported model at ``path``."""
        return cls(load_session(path, threads=threads), max_pixels=max_pixels)

    def stylize(self, content: bytes, style: bytes, params: StyleTransferParams) -> StylizedImage:
        """Stylise ``content`` with ``style`` and return a PNG.

        Raises:
            InvalidImageError: If either upload cannot be decoded.
            ImageTooLargeError: If either upload exceeds the pixel budget.
        """
        start = time.perf_counter()
        content_image = fit_within(
            decode_image(content, max_pixels=self.max_pixels), params.max_side
        )
        style_image = fit_within(decode_image(style, max_pixels=self.max_pixels), params.max_side)
        output = to_image(
            run_onnx(self.session, to_array(content_image), to_array(style_image), params.alpha)
        )
        if params.preserve_color:
            output = preserve_color(output, content_image)
        png = encode_png(output)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return StylizedImage(png, output.width, output.height, latency_ms)
