"""Typed, environment-overridable configuration for training, export and serving."""

from __future__ import annotations

import json
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

EncoderLayer = Literal["relu1_1", "relu2_1", "relu3_1", "relu4_1"]
ENCODER_LAYERS: tuple[EncoderLayer, ...] = ("relu1_1", "relu2_1", "relu3_1", "relu4_1")


class DeviceKind(StrEnum):
    """Compute device selection policy."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class InferenceBackend(StrEnum):
    """Runtime used to execute the style transfer network."""

    PYTORCH = "pytorch"
    ONNX = "onnx"


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PathsConfig(_Section):
    """Filesystem locations for datasets, checkpoints and exported artifacts."""

    content_dir: Path = PROJECT_ROOT / "data" / "content"
    style_dir: Path = PROJECT_ROOT / "data" / "style"
    checkpoint_dir: Path = PROJECT_ROOT / "checkpoints"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    vgg_weights: Path | None = None

    @property
    def onnx_model(self) -> Path:
        return self.artifact_dir / "adain.onnx"


class ModelConfig(_Section):
    """Architecture hyperparameters."""

    encoder_layers: tuple[EncoderLayer, ...] = ENCODER_LAYERS
    content_layer: EncoderLayer = "relu4_1"
    bottleneck_channels: int = Field(default=512, gt=0)
    eps: float = Field(default=1e-5, gt=0.0)
    pretrained_encoder: bool = True
    reflection_padding: bool = True

    @model_validator(mode="after")
    def _content_layer_is_deepest(self) -> Self:
        if self.content_layer != self.encoder_layers[-1]:
            raise ValueError("content_layer must be the deepest encoder layer")
        return self


class TrainConfig(_Section):
    """Optimisation and data-loading hyperparameters (paper defaults)."""

    seed: int = 42
    image_size: int = Field(default=512, ge=64)
    crop_size: int = Field(default=256, ge=32)
    batch_size: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    lr_decay: float = Field(default=5e-5, ge=0.0)
    max_iterations: int = Field(default=160_000, ge=1)
    content_weight: float = Field(default=1.0, ge=0.0)
    style_weight: float = Field(default=10.0, ge=0.0)
    num_workers: int = Field(default=4, ge=0)
    mixed_precision: bool = True
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    log_interval: int = Field(default=100, ge=1)
    checkpoint_interval: int = Field(default=10_000, ge=1)

    @model_validator(mode="after")
    def _crop_fits_image(self) -> Self:
        if self.crop_size > self.image_size:
            raise ValueError("crop_size must not exceed image_size")
        return self


class InferenceConfig(_Section):
    """Serving-time defaults and guardrails."""

    backend: InferenceBackend = InferenceBackend.ONNX
    default_alpha: float = Field(default=1.0, ge=0.0, le=1.0)
    max_image_side: int = Field(default=1024, ge=64, le=4096)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_upload_pixels: int = Field(default=40_000_000, gt=0)
    allowed_content_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")
    max_concurrency: int = Field(default=2, ge=1)
    queue_timeout_s: float = Field(default=10.0, gt=0.0)
    onnx_threads: int | None = Field(default=None, ge=1)


class Settings(BaseSettings):
    """Root configuration, overridable via ``ADAIN_<SECTION>__<FIELD>`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ADAIN_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    environment: Literal["dev", "test", "prod"] = "dev"
    device: DeviceKind = DeviceKind.AUTO
    paths: PathsConfig = PathsConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    inference: InferenceConfig = InferenceConfig()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


def main() -> None:
    """Print the resolved configuration as JSON."""
    print(json.dumps(get_settings().model_dump(mode="json"), indent=2))
