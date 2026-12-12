---
title: Brushstroke
emoji: 🎨
colorFrom: yellow
colorTo: pink
sdk: static
app_file: index.html
license: mit
pinned: false
short_description: Turn any photo into a painting, right in your browser
---

# Brushstroke

Turn any photo into a painting. Brushstroke runs arbitrary neural style transfer with
Adaptive Instance Normalization ([Huang & Belongie, ICCV 2017](https://arxiv.org/abs/1703.06868))
entirely in your browser: pick a photo and an artwork, slide to choose how much style, and drag
across the result to compare. Your pictures never leave your device.

- VGG-19 encoder and a decoder trained on MS-COCO and WikiArt (21,190 iterations on a T4).
- Exported to ONNX and run client-side with ONNX Runtime Web (WebAssembly).
- Source, training code, FastAPI service and Docker image:
  [alvin19111997/adain-style-transfer](https://github.com/alvin19111997/adain-style-transfer).
