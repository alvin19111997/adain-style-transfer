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
  vgg_encoder.py  frozen VGG-19 (relu1_1..relu4_1)
  adain.py      AdaIN layer and statistics
  decoder.py    mirrored decoder
  network.py    StyleTransferNet
tests/          pytest suite
data/           content (MS-COCO) and style (WikiArt) images, not versioned
checkpoints/    training checkpoints, not versioned
artifacts/      exported ONNX models and benchmark reports, not versioned
```

## Roadmap

- [x] Repository setup
- [x] VGG-19 encoder, AdaIN layer, decoder
- [ ] Losses and data pipeline
- [ ] Training and ablations
- [ ] ONNX export and latency benchmark
- [ ] FastAPI service, web UI, Docker deployment
