import base64
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient

from adain.app import create_app
from adain.config import InferenceBackend, InferenceConfig, PathsConfig, Settings
from adain.inference import StylizerEngine


def _png(size: tuple[int, int] = (48, 40), color: tuple[int, int, int] = (180, 30, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _settings(tmp_path: Path, **inference: Any) -> Settings:
    base: dict[str, Any] = {"max_image_side": 128, "max_concurrency": 1}
    return Settings(
        paths=PathsConfig(artifact_dir=tmp_path),
        inference=InferenceConfig(**{**base, **inference}),
    )


def _files(
    content: bytes | None = None, style: bytes | None = None, kind: str = "image/png"
) -> dict[str, tuple[str, bytes, str]]:
    return {
        "content": ("content.png", content if content is not None else _png(), kind),
        "style": ("style.png", style if style is not None else _png((32, 32), (20, 90, 200)), kind),
    }


@pytest.fixture
def client(onnx_model: Path, tmp_path: Path) -> TestClient:
    engine = StylizerEngine.from_path(onnx_model, threads=1)
    return TestClient(create_app(_settings(tmp_path), engine=engine))


def test_health_ok_with_engine(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["backend"] == "onnx"


def test_health_degraded_without_model(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        body = client.get("/health").json()
        assert body == {**body, "status": "degraded", "model_loaded": False}
        response = client.post("/api/stylize", files=_files())
    assert response.status_code == 503
    assert response.json()["code"] == "model_unavailable"


def test_lifespan_loads_model_from_artifact_dir(onnx_model: Path, tmp_path: Path) -> None:
    (tmp_path / "adain.onnx").write_bytes(onnx_model.read_bytes())
    with TestClient(create_app(_settings(tmp_path))) as client:
        assert client.get("/health").json()["model_loaded"] is True


def test_index_serves_ui(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="alpha"' in response.text
    assert 'fetch("api/stylize"' in response.text


def test_stylize_returns_png_with_headers(client: TestClient) -> None:
    response = client.post("/api/stylize", files=_files(), data={"alpha": "0.5", "max_side": "64"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert float(response.headers["x-latency-ms"]) > 0
    assert response.headers["x-image-size"] == "48x40"
    assert Image.open(io.BytesIO(response.content)).size == (48, 40)


def test_stylize_json_format(client: TestClient) -> None:
    response = client.post(
        "/api/stylize",
        files=_files(content=_png((300, 200))),
        data={"response_format": "json", "max_side": "1000", "preserve_color": "true"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["output"] == {"width": 128, "height": 80}
    assert body["backend"] == "onnx"
    image = Image.open(io.BytesIO(base64.b64decode(body["image_base64"])))
    assert image.size == (128, 80)


@pytest.mark.parametrize(
    ("kwargs", "data", "status", "code"),
    [
        ({"kind": "text/plain"}, {}, 415, "unsupported_media_type"),
        ({"content": b"not an image"}, {}, 400, "invalid_image"),
        ({"content": b""}, {}, 400, "empty_file"),
        ({}, {"alpha": "1.5"}, 422, "invalid_parameters"),
        ({}, {"max_side": "10"}, 422, "invalid_parameters"),
    ],
)
def test_stylize_rejects_bad_requests(
    client: TestClient, kwargs: dict[str, Any], data: dict[str, str], status: int, code: str
) -> None:
    response = client.post("/api/stylize", files=_files(**kwargs), data=data)
    assert response.status_code == status
    assert response.json()["code"] == code


def test_stylize_rejects_large_upload(onnx_model: Path, tmp_path: Path) -> None:
    engine = StylizerEngine.from_path(onnx_model, threads=1)
    client = TestClient(create_app(_settings(tmp_path, max_upload_bytes=100), engine=engine))
    response = client.post("/api/stylize", files=_files())
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


def test_stylize_rejects_too_many_pixels(onnx_model: Path, tmp_path: Path) -> None:
    engine = StylizerEngine.from_path(onnx_model, threads=1, max_pixels=500)
    client = TestClient(create_app(_settings(tmp_path), engine=engine))
    response = client.post("/api/stylize", files=_files())
    assert response.status_code == 413
    assert response.json()["code"] == "image_too_large"


def test_stylize_returns_busy_when_slots_exhausted(onnx_model: Path, tmp_path: Path) -> None:
    engine = StylizerEngine.from_path(onnx_model, threads=1)
    app = create_app(_settings(tmp_path, queue_timeout_s=0.05), engine=engine)
    client = TestClient(app)
    assert app.state.slots.acquire(blocking=False)
    try:
        response = client.post("/api/stylize", files=_files())
    finally:
        app.state.slots.release()
    assert response.status_code == 503
    assert response.json()["code"] == "busy"
    assert client.post("/api/stylize", files=_files()).status_code == 200


def test_create_app_rejects_pytorch_backend(tmp_path: Path) -> None:
    settings = _settings(tmp_path, backend=InferenceBackend.PYTORCH)
    with pytest.raises(ValueError, match="ONNX"):
        create_app(settings)


def test_openapi_documents_endpoint(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert "/api/stylize" in schema["paths"]
    assert "/health" in schema["paths"]


def test_example_images_are_served(client: TestClient) -> None:
    for name in ("dog.jpg", "starry_night.jpg"):
        response = client.get(f"/examples/{name}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content[:3] == b"\xff\xd8\xff"
        assert "max-age" in response.headers["cache-control"]


def test_unknown_example_is_not_found(client: TestClient) -> None:
    for name in ("missing.jpg", "..%2Findex.html", "index.html"):
        response = client.get(f"/examples/{name}")
        assert response.status_code == 404
    assert client.get("/examples/missing.jpg").json()["code"] == "not_found"


def test_ui_offers_the_example(client: TestClient) -> None:
    html = client.get("/").text
    assert 'id="example"' in html
    assert 'fetch("examples/" + name)' in html
