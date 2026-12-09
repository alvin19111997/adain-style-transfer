import pytest
import torch
from pydantic import ValidationError

import adain
from adain.config import (
    ENCODER_LAYERS,
    DeviceKind,
    InferenceBackend,
    ModelConfig,
    Settings,
    TrainConfig,
    get_settings,
)
from adain.runtime import resolve_device, seed_everything
from adain.schemas import HealthResponse, ImageMeta, StyleTransferParams, StyleTransferResult


def test_package_exposes_version() -> None:
    assert isinstance(adain.__version__, str)
    assert adain.__version__.count(".") >= 2


def test_default_settings_match_paper() -> None:
    settings = get_settings()
    assert settings.environment == "test"
    assert settings.model.encoder_layers == ENCODER_LAYERS
    assert settings.model.content_layer == "relu4_1"
    assert settings.train.learning_rate == pytest.approx(1e-4)
    assert settings.train.batch_size == 8
    assert (settings.train.image_size, settings.train.crop_size) == (512, 256)


def test_settings_singleton_is_cached() -> None:
    assert get_settings() is get_settings()


def test_nested_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADAIN_TRAIN__STYLE_WEIGHT", "2.5")
    monkeypatch.setenv("ADAIN_INFERENCE__BACKEND", "onnx")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.train.style_weight == pytest.approx(2.5)
    assert settings.inference.backend is InferenceBackend.ONNX


def test_settings_are_immutable() -> None:
    settings = get_settings()
    with pytest.raises(ValidationError):
        settings.train.batch_size = 16  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"crop_size": 600, "image_size": 512},
        {"learning_rate": 0.0},
        {"batch_size": 0},
        {"unknown_field": 1},
    ],
)
def test_train_config_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TrainConfig(**kwargs)  # type: ignore[arg-type]


def test_model_config_requires_deepest_content_layer() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(content_layer="relu3_1")


def test_settings_serialise_round_trip() -> None:
    settings = get_settings()
    restored = Settings.model_validate(settings.model_dump())
    assert restored == settings


@pytest.mark.parametrize("alpha", [-0.01, 1.01])
def test_params_reject_out_of_range_alpha(alpha: float) -> None:
    with pytest.raises(ValidationError):
        StyleTransferParams(alpha=alpha)


def test_params_defaults() -> None:
    params = StyleTransferParams()
    assert params.alpha == 1.0
    assert params.preserve_color is False


def test_result_and_health_schemas() -> None:
    result = StyleTransferResult(
        backend=InferenceBackend.ONNX,
        alpha=0.5,
        output=ImageMeta(width=512, height=384),
        latency_ms=12.3,
    )
    assert result.model_dump(mode="json")["backend"] == "onnx"
    health = HealthResponse(
        status="ok", version=adain.__version__, backend="pytorch", device="cpu", model_loaded=False
    )
    assert health.backend is InferenceBackend.PYTORCH


def test_resolve_device_cpu_and_auto() -> None:
    assert resolve_device(DeviceKind.CPU).type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA present")
def test_resolve_device_unavailable_cuda_raises() -> None:
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device(DeviceKind.CUDA)


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    first = torch.randn(4, 4)
    seed_everything(123)
    second = torch.randn(4, 4)
    assert torch.equal(first, second)


def test_torch_tensor_ops_available() -> None:
    x = torch.randn(2, 3, 8, 8)
    assert x.mean(dim=(2, 3)).shape == (2, 3)
