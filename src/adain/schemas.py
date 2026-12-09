"""Pydantic v2 contracts shared by the inference service, CLI and benchmarks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from adain.config import InferenceBackend


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StyleTransferParams(_Schema):
    """User-controllable parameters for a single stylisation request."""

    alpha: float = Field(default=1.0, ge=0.0, le=1.0, description="Content-style trade-off.")
    preserve_color: bool = Field(default=False, description="Keep the content image palette.")
    max_side: int = Field(default=512, ge=64, le=4096, description="Longest output side in px.")


class ImageMeta(_Schema):
    """Dimensions of an image tensor or file."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)


class StyleTransferResult(_Schema):
    """Metadata describing a completed stylisation."""

    backend: InferenceBackend
    alpha: float = Field(ge=0.0, le=1.0)
    output: ImageMeta
    latency_ms: float = Field(ge=0.0)
    image_base64: str | None = Field(default=None, description="PNG bytes, base64-encoded.")


class HealthResponse(_Schema):
    """Liveness and readiness information."""

    status: Literal["ok", "degraded"]
    version: str
    backend: InferenceBackend
    device: str
    model_loaded: bool


class ErrorResponse(_Schema):
    """Uniform error envelope."""

    detail: str
    code: str
