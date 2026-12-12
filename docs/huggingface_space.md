# Deploy to Hugging Face Spaces

Live demo: https://huggingface.co/spaces/reuben1997/brushstroke

Two deployment targets share the same exported model:

- **Static Space (deployed, free):** `web/` runs the model in the visitor's browser with
  ONNX Runtime Web (WebAssembly). No server; pictures never leave the device.
- **Docker (FastAPI service):** the torch-free image below, for any container host. Hugging
  Face now requires a paid plan for Docker and Gradio Spaces.

## Static Space (in-browser)

1. Export the model (step 1 below), then assemble the Space:

   ```powershell
   uv run python scripts/build_space.py --output dist/space
   ```

   This writes `index.html`, `brushstroke.js`, `adain.onnx`, `examples/` and a `README.md`
   with `sdk: static` front matter.
2. huggingface.co → New Space → SDK **Static**, template **Blank**.
3. *Files → Add file → Upload files*: upload everything in `dist/space` (keep `examples/` as
   a folder). The 28 MB `adain.onnx` is stored with Xet/LFS automatically.
4. Open `https://<user>-<space>.static.hf.space`: the status pill turns to *Model ready*.

Measured on the deployed Space: 4.3 s for a 288×384 image on a laptop, single-threaded WASM
(Hugging Face static hosting does not send the COOP/COEP headers that WASM threads need).

# Docker service

The service is a FastAPI app (`adain.app:create_app`) that serves the browser UI at `/`,
`POST /api/stylize` and `GET /health`. The Docker image contains ONNX Runtime but no PyTorch.

## 1. Build the model file

After the Kaggle run (`docs/kaggle_training.md`) you have `checkpoints/decoder_final.pth`:

```powershell
uv run adain-export --decoder checkpoints/decoder_final.pth
```

This writes `artifacts/adain.onnx` (about 27 MB) and checks it against PyTorch.

## 2. Run locally

```powershell
uv run uvicorn adain.app:create_app --factory --port 7860
```

Open http://127.0.0.1:7860. Without `artifacts/adain.onnx` the app still starts, `/health`
reports `degraded`, and `/api/stylize` returns 503.

With Docker installed:

```powershell
docker build -t adain .
docker run --rm -p 7860:7860 adain
```

## 3. Docker Space (paid plan)

1. huggingface.co → New Space → SDK **Docker** (blank template), hardware **CPU basic**.
2. The Space `README.md` needs `sdk: docker` and `app_port: 7860` front matter.
3. Push `Dockerfile`, `.dockerignore`, `pyproject.toml`, `README.md`,
   `requirements/serve.txt`, `src/` and `artifacts/adain.onnx` (tracked with Git LFS).
4. The Space builds the image and starts it; the *Logs* tab shows the build and the
   `loaded /app/artifacts/adain.onnx` line. `GET /health` reports `"model_loaded": true`.

## Configuration

Every setting can be overridden with `ADAIN_<SECTION>__<FIELD>` environment variables
(Space → Settings → Variables), for example:

| Variable | Default | Meaning |
|---|---|---|
| `ADAIN_INFERENCE__MAX_IMAGE_SIDE` | 1024 | Largest output side a client may request |
| `ADAIN_INFERENCE__MAX_UPLOAD_BYTES` | 10485760 | Per-file upload limit |
| `ADAIN_INFERENCE__MAX_CONCURRENCY` | 2 | Stylisations running at once; others wait |
| `ADAIN_INFERENCE__QUEUE_TIMEOUT_S` | 10 | Wait before answering 503 `busy` |
| `ADAIN_INFERENCE__ONNX_THREADS` | all cores | ONNX Runtime intra-op threads |

## Keeping dependencies in sync

`requirements/serve.txt` is generated from `uv.lock`. After changing dependencies:

```powershell
uv run python scripts/export_serve_requirements.py
```

`tests/test_serving_assets.py` fails if the file is out of date.
