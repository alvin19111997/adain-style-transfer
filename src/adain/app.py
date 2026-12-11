"""FastAPI service: health, the stylisation endpoint and the browser UI."""

from __future__ import annotations

import base64
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import ValidationError

import adain
from adain.config import InferenceBackend, Settings, get_settings
from adain.inference import ImageTooLargeError, InvalidImageError, StylizerEngine
from adain.schemas import (
    ErrorResponse,
    HealthResponse,
    ImageMeta,
    StyleTransferParams,
    StyleTransferResult,
)

logger = logging.getLogger(__name__)

ResponseFormat = Literal["png", "json"]
EXAMPLE_IMAGES: tuple[str, ...] = ("dog.jpg", "starry_night.jpg")


class ServiceError(Exception):
    """Error mapped to an :class:`ErrorResponse` with an HTTP status."""

    def __init__(self, status_code: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail


def _load_engine(settings: Settings) -> StylizerEngine | None:
    path = settings.paths.onnx_model
    if not path.is_file():
        logger.warning("model not found at %s; serving in degraded mode", path)
        return None
    engine = StylizerEngine.from_path(
        path,
        threads=settings.inference.onnx_threads,
        max_pixels=settings.inference.max_upload_pixels,
    )
    logger.info("loaded %s", path)
    return engine


def _read_upload(upload: UploadFile, settings: Settings, field: str) -> bytes:
    allowed = settings.inference.allowed_content_types
    if upload.content_type not in allowed:
        raise ServiceError(
            415, "unsupported_media_type", f"{field}: expected one of {', '.join(allowed)}"
        )
    limit = settings.inference.max_upload_bytes
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise ServiceError(413, "payload_too_large", f"{field}: larger than {limit} bytes")
    if not data:
        raise ServiceError(400, "empty_file", f"{field}: file is empty")
    return data


def create_app(settings: Settings | None = None, engine: StylizerEngine | None = None) -> FastAPI:
    """Build the application.

    Args:
        settings: Configuration; defaults to :func:`get_settings`.
        engine: Pre-built engine; if omitted, the ONNX model at
            ``settings.paths.onnx_model`` is loaded at startup when present.

    Raises:
        ValueError: If a backend other than ONNX is configured.
    """
    settings = settings or get_settings()
    if settings.inference.backend is not InferenceBackend.ONNX:
        raise ValueError("the service only supports the ONNX backend")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.engine is None:
            app.state.engine = _load_engine(settings)
        yield

    app = FastAPI(
        title="AdaIN Style Transfer",
        version=adain.__version__,
        lifespan=lifespan,
        responses={code: {"model": ErrorResponse} for code in (400, 413, 415, 422, 503)},
    )
    app.state.engine = engine
    app.state.slots = threading.BoundedSemaphore(settings.inference.max_concurrency)
    static = files("adain").joinpath("static")
    index_html = static.joinpath("index.html").read_text(encoding="utf-8")
    examples = {name: static.joinpath("examples", name).read_bytes() for name in EXAMPLE_IMAGES}

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        body = ErrorResponse(detail=exc.detail, code=exc.code)
        return JSONResponse(body.model_dump(), status_code=exc.status_code)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(index_html)

    @app.get("/examples/{name}", include_in_schema=False)
    def example(name: str) -> Response:
        if name not in examples:
            raise ServiceError(404, "not_found", f"unknown example image: {name}")
        return Response(
            examples[name],
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        loaded = request.app.state.engine is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            version=adain.__version__,
            backend=settings.inference.backend,
            device="cpu",
            model_loaded=loaded,
        )

    @app.post(
        "/api/stylize",
        responses={200: {"content": {"image/png": {}}, "model": StyleTransferResult}},
    )
    def stylize(
        request: Request,
        content: Annotated[UploadFile, File(description="Content image.")],
        style: Annotated[UploadFile, File(description="Style image.")],
        alpha: Annotated[float, Form()] = settings.inference.default_alpha,
        preserve_color: Annotated[bool, Form()] = False,
        max_side: Annotated[int, Form()] = 512,
        response_format: Annotated[ResponseFormat, Form()] = "png",
    ) -> Response:
        """Stylise ``content`` with ``style``; returns PNG bytes or JSON with base64."""
        try:
            params = StyleTransferParams(
                alpha=alpha,
                preserve_color=preserve_color,
                max_side=min(max_side, settings.inference.max_image_side),
            )
        except ValidationError as exc:
            message = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors())
            raise ServiceError(422, "invalid_parameters", message) from None

        current: StylizerEngine | None = request.app.state.engine
        if current is None:
            raise ServiceError(503, "model_unavailable", "model is not loaded")
        content_bytes = _read_upload(content, settings, "content")
        style_bytes = _read_upload(style, settings, "style")

        slots: threading.BoundedSemaphore = request.app.state.slots
        if not slots.acquire(timeout=settings.inference.queue_timeout_s):
            raise ServiceError(503, "busy", "server is busy; retry shortly")
        try:
            result = current.stylize(content_bytes, style_bytes, params)
        except InvalidImageError as exc:
            raise ServiceError(400, "invalid_image", str(exc)) from None
        except ImageTooLargeError as exc:
            raise ServiceError(413, "image_too_large", str(exc)) from None
        finally:
            slots.release()

        headers = {
            "X-Latency-Ms": f"{result.latency_ms:.1f}",
            "X-Image-Size": f"{result.width}x{result.height}",
        }
        if response_format == "json":
            body = StyleTransferResult(
                backend=settings.inference.backend,
                alpha=params.alpha,
                output=ImageMeta(width=result.width, height=result.height),
                latency_ms=result.latency_ms,
                image_base64=base64.b64encode(result.png).decode("ascii"),
            )
            return JSONResponse(body.model_dump(mode="json"), headers=headers)
        return Response(result.png, media_type="image/png", headers=headers)

    return app
