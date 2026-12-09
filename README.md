# adain-style-transfer

Arbitrary, real-time neural style transfer with Adaptive Instance Normalization
([Huang & Belongie, ICCV 2017](https://arxiv.org/abs/1703.06868)), implemented in PyTorch
with ONNX Runtime export, a FastAPI service and a web UI.

## Quickstart

```bash
uv sync
uv run pytest
uv run adain-config
```

Optional extras: `uv sync --extra export` (ONNX), `uv sync --extra serve` (API).

## Configuration

All settings live in `src/adain/config.py` and can be overridden with environment variables
using the `ADAIN_<SECTION>__<FIELD>` convention (see `.env.example`).

## Layout

```
src/adain/
  config.py     typed settings
  schemas.py    API / result contracts
  runtime.py    device resolution and seeding
tests/          pytest suite
data/           content (MS-COCO) and style (WikiArt) images, not versioned
checkpoints/    training checkpoints, not versioned
artifacts/      exported ONNX models and benchmark reports, not versioned
```

## Roadmap

- [x] Repository setup
- [ ] VGG-19 encoder (original `vgg_normalised.pth` weights), AdaIN layer, decoder
- [ ] Losses and data pipeline
- [ ] Training on Kaggle GPUs and ablations
- [ ] ONNX export and latency benchmark
- [ ] FastAPI service, web UI, deployment to Hugging Face Spaces and Render
