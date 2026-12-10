# Deploy to Hugging Face Spaces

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

## 3. Create the Space

1. huggingface.co → New Space → SDK **Docker**, hardware **CPU basic**, visibility of your choice.
2. The Space is a git repository. Its `README.md` must start with this front matter:

   ```yaml
   ---
   title: AdaIN Style Transfer
   emoji: 🎨
   colorFrom: green
   colorTo: gray
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

3. Push these paths from this repository to the Space: `Dockerfile`, `.dockerignore`,
   `pyproject.toml`, `README.md` (with the front matter above), `requirements/serve.txt`,
   `src/`, and `artifacts/adain.onnx`. The model file is larger than 10 MB, so track it with
   Git LFS in the Space repository (`git lfs track "*.onnx"`).
4. The Space builds the image and starts it; the *Logs* tab shows the build and the
   `loaded /app/artifacts/adain.onnx` line.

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
