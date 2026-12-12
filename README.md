# adain-style-transfer

Arbitrary, real-time neural style transfer with Adaptive Instance Normalization
([Huang & Belongie, ICCV 2017](https://arxiv.org/abs/1703.06868)), implemented in PyTorch
with ONNX Runtime export, a FastAPI service and a web UI.

**Live demo: [Brushstroke](https://huggingface.co/spaces/reuben1997/brushstroke)**, the trained
model running entirely in your browser with ONNX Runtime Web.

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

## Results

Decoder trained on a free Kaggle T4 for 21,190 iterations (batch 4, Adam 1e-4, style weight 5,
fp16 mixed precision) on 10,167 MS-COCO photos and 8,476 WikiArt paintings: 3.8 GPU hours.
Setup and measured timings: [`docs/kaggle_training.md`](docs/kaggle_training.md).

![Held-out style transfer at four strengths](docs/results/alpha_grid.jpg)

Row 1: WikiArt paintings excluded from training. Row 2: COCO `val2017` photos. Rows 3–6: the
trained decoder at alpha 0.25, 0.5, 0.75 and 1.0.

![Training loss curves](docs/results/loss_curves.png)

Averaged over the logged iterations, the total loss fell from 20.6 (first 2k iterations) to
9.7 (last 2k), content loss from 10.0 to 5.5 and style loss from 2.1 to 0.84. Each point is one
batch of 4, hence the noise, and the curves are still falling at the end of the run.

### Style-weight ablation (held out)

One decoder per style weight, 2,000 iterations each from the same seed, scored on 8 held-out
photo/painting pairs ([full table](docs/results/ablation.md)). Lower is closer: content distance
is the `relu4_1` MSE to the photo, style distance the multi-layer mean/std loss to the painting.

| style_weight | content distance (alpha 1) | style distance (alpha 1) |
|---:|---:|---:|
| 1 | 10.00 | 2.53 |
| 5 | 16.60 | **2.08** |
| 10 | 18.99 | 2.25 |
| 20 | 21.72 | 2.32 |

Raising the style weight from 1 to 5 buys the largest drop in style distance; going past 5
costs more content without improving style on unseen paintings, so 5 is the setting used for
the main run. These are short runs on 8 pairs: a comparison between settings, not a benchmark.

## Roadmap

- [x] Repository setup
- [x] VGG-19 encoder, AdaIN layer, decoder
- [x] Losses and data pipeline
- [x] Training and ablations
- [x] ONNX export and latency benchmark
- [x] FastAPI service, web UI, Docker image, in-browser deployment on Hugging Face Spaces
