# syntax=docker/dockerfile:1.7
# Torch-free serving image for Hugging Face Spaces (Docker SDK, port 7860).
# Requires artifacts/adain.onnx: create it with `uv run adain-export --decoder <decoder.pth>`.

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --no-deps --wheel-dir /wheels .

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ADAIN_ENVIRONMENT=prod \
    ADAIN_INFERENCE__BACKEND=onnx \
    ADAIN_PATHS__ARTIFACT_DIR=/app/artifacts \
    PORT=7860
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements/serve.txt /tmp/serve.txt
RUN pip install --requirement /tmp/serve.txt && rm /tmp/serve.txt
COPY --from=build /wheels /tmp/wheels
RUN pip install --no-deps /tmp/wheels/*.whl && rm -rf /tmp/wheels
COPY --chown=user:user artifacts/adain.onnx /app/artifacts/adain.onnx
USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"]
CMD ["sh", "-c", "exec uvicorn adain.app:create_app --factory --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers"]
