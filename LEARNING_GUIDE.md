# AdaIN Style Transfer — Learning Guide

You can read this side by side with the code. Each build step adds one **Storyteller Walkthrough** section.

---

## Step 1 — Repository Setup

### a) What we built and why it matters in production

We built a project that installs, gets configured, and runs tests before writing any deep learning code. The files:

| File | Role |
|---|---|
| `pyproject.toml` | Single source of truth: dependencies, optional extras (`export`, `serve`), dev tools, pytest/ruff/mypy config, a console script |
| `.python-version` | Pins the interpreter to 3.12 so `uv` gives every machine the same Python |
| `uv.lock` | Exact resolved versions of every transitive dependency so builds are byte-for-byte reproducible |
| `src/adain/config.py` | Typed, validated, immutable settings that can be overridden through the environment |
| `src/adain/schemas.py` | Pydantic contracts the API, CLI and benchmark will all share |
| `src/adain/runtime.py` | Device selection and RNG seeding |
| `tests/` | 19 smoke tests that guard the config contracts |

Why this matters: most ML projects that fall apart do so because of their setup, not their model. Typical failures are "works on my machine", hyperparameters hard-coded in five places, a training run you can't reproduce, or an API that accepts `alpha=7`. Fixing these now makes every later step cheaper. When an interviewer opens your repo, this is the first thing they see.

### b) End-to-end flow through the code

```
environment / .env                       pyproject.toml
   │  ADAIN_TRAIN__STYLE_WEIGHT=2.5         │  [project.scripts] adain-config
   ▼                                        ▼
Settings (pydantic-settings BaseSettings)  ──►  get_settings()  (lru_cache singleton)
   ├── paths:     PathsConfig      (data/, checkpoints/, artifacts/, onnx_model property)
   ├── model:     ModelConfig      (relu1_1..relu4_1, content_layer=relu4_1, eps)
   ├── train:     TrainConfig      (lr=1e-4, batch=8, 512→256 crop, style_weight=10, AMP)
   └── inference: InferenceConfig  (backend, default_alpha, upload limits)
            │
            ├──► runtime.resolve_device(settings.device) → torch.device("cuda"|"mps"|"cpu")
            ├──► runtime.seed_everything(settings.train.seed)
            └──► schemas.StyleTransferParams / StyleTransferResult / HealthResponse
                   (used by app.py in Step 6, benchmark.py in Step 5)
```

Here is how one value travels. You export `ADAIN_TRAIN__STYLE_WEIGHT=2.5`. `pydantic-settings` drops the `ADAIN_` prefix, splits on the `__` nested delimiter, and lands in `Settings.train.style_weight`. Pydantic converts the string `"2.5"` to the float `2.5` and checks `ge=0.0`. Then `TrainConfig._crop_fits_image` runs as a cross-field check. The result is frozen, and `get_settings()` caches it. In Step 4, `train.py` will read `get_settings().train.style_weight` and never parse an env var itself.

The defaults are the values from the paper on purpose: Adam with lr 1e-4, batch 8, images resized to 512 and randomly cropped to 256, style weight λ=10, and content and AdaIN target taken at `relu4_1`. `ModelConfig._content_layer_is_deepest` turns a fact about the paper into a check. The decoder inverts the deepest encoder layer, so any other choice is a bug and should fail right away.

`tests/conftest.py` has an autouse fixture. It sets `ADAIN_ENVIRONMENT=test` and clears the `lru_cache` before and after each test, so one test's env overrides can't leak into another's. Without this, `test_nested_env_override` would make the suite pass or fail depending on test order.

### c) Why these choices over the alternatives

- **uv vs pip/poetry/conda:** uv is a single Rust binary. It resolves and installs 10–100× faster, manages the Python version itself, and writes a cross-platform lockfile. Poetry is slower and doesn't manage interpreters. Conda resolves slowly and mixes channels. In 2026 uv is the default most teams reach for.
- **`src/` layout vs a flat package:** with `src/`, tests run against the *installed* package, not whatever happens to be in the working directory. Packaging bugs such as a missing `py.typed` or a module left out of the wheel show up in CI instead of in production.
- **Optional extras (`export`, `serve`):** the training box doesn't need FastAPI, and the serving container doesn't need training tooling. Extras keep each deployable image small. In Step 6 the Docker image will install CPU-only torch plus `serve`.
- **Torch from PyPI (no custom index):** on Linux this gives CUDA wheels for GPU training, on macOS it gives MPS support, and Windows gets CPU. For the Hugging Face Spaces image we'll pin the CPU wheel index inside the Dockerfile, where image size matters.
- **pydantic-settings vs argparse/YAML/Hydra:** you get one typed object, validated when it's built, with 12-factor env overrides and no new DSL to learn. Hydra is great for sweeping many experiments, but it's heavy for one model and its types are weaker. The ablation script in Step 4 will just build `TrainConfig(style_weight=w)` objects.
- **Frozen config:** nothing can quietly change a hyperparameter halfway through a run. To change one you make a new object with `model_copy(update=...)`, so changes are always explicit.
- **`extra="forbid"`:** a typo like `stlye_weight=5` raises an error. Otherwise it would be silently ignored and you'd spend a day wondering why the ablation shows no effect.
- **`seed_everything(deterministic=False)` by default:** deterministic cuDNN can cost 10–30% throughput. Use it while debugging and turn it off when training at scale.
- **Strict mypy + ruff in the same pyproject:** you get one source of tool config, and reviewers see a codebase that is type-checked end to end.

Verification state after Step 1: `uv run pytest` → 19 passed, `ruff check` and `ruff format --check` clean, `mypy --strict src` reports no issues.

### d) Interview questions

**Q1. "How do you make an ML training run reproducible?"**
*Model answer:* Reproducibility comes in layers. **Environment:** lock the exact dependency versions (`uv.lock`), the Python version, and ideally the CUDA/driver versions in a container image. **Config:** keep all hyperparameters in one versioned, validated object, and log it alongside every checkpoint. **Randomness:** seed Python, NumPy and torch (CPU and all GPUs), seed DataLoader workers through `worker_init_fn` and a seeded `Generator`, and when you need bit-exact results enable `cudnn.deterministic` and `torch.use_deterministic_algorithms(True)`. **Data:** version the dataset or its manifest and hash it. Be honest about the limits: even with all of this, results across different GPU architectures or library versions can differ in the last bits, so the goal is statistical reproducibility, with bit-exactness only on the same hardware.

**Q2. "Why validate config with Pydantic instead of reading a YAML dict?"**
*Model answer:* A dict fails late. A typo or a wrong type shows up hours into a GPU run, or never shows up because a default silently takes its place. Pydantic fails at startup. It converts types, enforces bounds like `alpha ∈ [0, 1]` and `crop ≤ image_size`, rejects unknown keys, and gives you IDE autocompletion and mypy checking. The same models also produce JSON Schema, which is how FastAPI documents and validates request bodies, so training config and API contracts use one mechanism. The cost is a dependency and some boilerplate, which is cheap next to one wasted GPU-day.

**Q3. "You have one repo that trains on GPU and serves on a CPU container. How do you manage dependencies?"**
*Model answer:* Keep one `pyproject.toml` with a lean core and optional extras per role (`serve`, `export`), plus a dev dependency group that never ships. Use one lockfile so every environment resolves the same versions. The serving Dockerfile installs `.[serve]` with the CPU-only torch index, or better, ships an ONNX model and drops torch entirely, and uses a multi-stage build to keep the image small. CI runs the same lockfile. This avoids diverging `requirements-*.txt` files and the "version skew between train and serve" class of bug, such as a preprocessing change that alters outputs.

---

## Step 2 — Paper Architecture: Encoder, AdaIN, Decoder

### a) What we built and why it matters in production

| File | Role |
|---|---|
| `src/adain/vgg_encoder.py` | `VGGEncoder`: frozen VGG-19 split at `relu1_1`, `relu2_1`, `relu3_1`, `relu4_1`. It returns an `EncoderFeatures` NamedTuple. |
| `src/adain/adain.py` | `calc_mean_std`, `adaptive_instance_norm`, `blend`, plus the `AdaIN` module, which has no parameters. |
| `src/adain/decoder.py` | `Decoder`: a 9-conv mirror of the encoder (3.5M parameters) that maps `relu4_1` features back to RGB. |
| `src/adain/network.py` | `StyleTransferNet`: encoder → AdaIN → decoder, with `from_config()` and `transfer()` for training. |
| `tests/test_vgg_encoder.py`, `test_adain.py`, `test_decoder.py` | 41 new tests covering shapes, feature statistics, freezing, padding, weight loading, alpha blending and gradient routing. |

This is the whole model from the paper. Only the decoder learns, and everything else is fixed maths. That split is why AdaIN is fast in production. Stylising an image takes one forward pass, around tens of milliseconds on a GPU, instead of the hundreds of optimisation steps Gatys needs. And because AdaIN has no parameters tied to particular styles, one model handles **any** style image it has never seen.

### b) End-to-end tensor flow

```
content (N,3,H,W) in [0,1]          style (N|1,3,H',W') in [0,1]
        │                                     │
        ▼  VGGEncoder.normalize: (x - ImageNet mean) / std
        ▼  slices[0] → relu1_1 (N, 64, H,   W)
        ▼  slices[1] → relu2_1 (N,128, H/2, W/2)
        ▼  slices[2] → relu3_1 (N,256, H/4, W/4)
        ▼  slices[3] → relu4_1 (N,512, H/8, W/8)
        │                                     │
   encoder.encode(content)             encoder(style) → EncoderFeatures (all 4 kept for the Step 3 style loss)
        │                                     │
        └──────────► AdaIN.forward(content_feat, style_feats.relu4_1, alpha) ◄┘
                       calc_mean_std → μ(x), σ(x), μ(y), σ(y)   each (N,512,1,1)
                       t = σ(y)·(x − μ(x))/σ(x) + μ(y)          (N,512,H/8,W/8)
                       t = α·t + (1−α)·x                         blend()
                                     │
                                     ▼  Decoder.net: conv 512→256, up×2, 3× conv 256, conv 256→128,
                                        up×2, conv 128, conv 128→64, up×2, conv 64, conv 64→3 (no ReLU)
                                     ▼
                          stylised image (N,3,H,W), unclamped
```

`StyleTransferNet.transfer()` returns `TransferFeatures(target=t, style_features=...)`. Step 3 needs both. The content loss compares `encoder(decoder(t)).relu4_1` with `t`. The style loss compares the mean and std of the generated image's four feature maps with the style's four feature maps.

Some details worth tracing in the code:
- **Slice indices** `(0,2),(2,7),(7,12),(12,21)` in `_SLICE_BOUNDS` are torchvision's `vgg19().features` positions just after each `reluX_1`. The encoder discards everything after index 21, so it never computes `relu4_2` and beyond.
- **`ceil_mode=True` on max-pool**: an odd-sized 63×65 input still maps to `ceil(63/8)×ceil(65/8) = 8×9`, so the API won't crash on odd image sizes.
- **Encoder freezing**: `requires_grad_(False)` stops gradients, and the overridden `train()` keeps the encoder in eval mode even when the trainer calls `model.train()`. The test `test_network_gradients_reach_only_decoder` checks that backprop fills `.grad` for decoder parameters only.
- **Style batch broadcasting**: `adaptive_instance_norm` accepts a style with batch size 1 against a content batch of N. The API will rely on this when it applies one style to several images.
- **Weight loading**: `VGGEncoder(weights=...)` accepts `"imagenet"` (torchvision download), a `Path` to a state dict (with or without the `features.` prefix, and classifier keys are dropped), or `None` (random init, used in tests so CI needs no network). `StyleTransferNet.from_config` resolves weights in this order: explicit argument, `ADAIN_PATHS__VGG_WEIGHTS`, ImageNet.

### c) Why these choices

- **AdaIN (feed-forward) vs Gatys (iterative optimisation):** Gatys runs gradient descent on the pixels for every image, which takes seconds to minutes and is fine for art but unusable behind an API. Johnson-style feed-forward nets are fast but you have to train one network per style. AdaIN is fast **and** works with arbitrary styles, because style lives only in the first- and second-order feature statistics that it swaps in at inference time. The cost is a little quality compared with Gatys on very fine textures.
- **Frozen pretrained VGG-19 vs end-to-end training:** the encoder is a fixed perceptual feature space. If it were trainable, the losses (which are measured in that same space) could be "won" by collapsing the features, and you would also need far more data and compute. VGG specifically: its feature statistics are known to capture texture well. ResNet features stylise noticeably worse, because their residual paths and BatchNorm spread texture information differently.
- **Truncating at `relu4_1`:** deeper layers hold too much semantics and too little spatial detail, so the decoder can't reconstruct the image well. Shallower layers keep too little content structure. `relu4_1` is the paper's balance point.
- **Instance statistics (per sample, per channel) vs batch statistics:** style is a property of one image, so computing mean and std across a batch (BatchNorm) would mix different styles together. That is also why the decoder has **no normalisation layers** at all: a BatchNorm in the decoder would wash out the statistics AdaIN just injected. The test `test_decoder_mirrors_encoder_depth` asserts there is no BatchNorm.
- **Nearest upsampling + conv vs transposed conv:** transposed convolutions produce checkerboard artefacts because their kernels overlap unevenly. Nearest upsampling followed by a 3×3 conv avoids that.
- **Reflection padding vs zero padding:** zero padding creates a dark border that the decoder learns to reproduce as frame artefacts. Reflection padding continues the image content outwards. ONNX exports it as a standard `Pad(mode=reflect)` op, so it remains deployable in Step 5.
- **Normalising inside the encoder:** API callers send plain `[0,1]` RGB, and ImageNet normalisation is stored as buffers inside the module. That way it is saved with the model and exported to ONNX with it, which removes a whole class of train/serve skew bugs.
- **Population variance (`unbiased=False`) plus `eps` inside the sqrt:** you get exact statistics for the given feature map, and a flat or constant region can't cause division by zero (`test_adain_constant_content_is_finite`).
- **Unclamped decoder output:** clamping during training kills gradients for out-of-range pixels, so we only clamp at inference.

Verification state after Step 2: `uv run pytest` → 60 passed (1 slow ImageNet-download test excluded by default; run it with `uv run pytest -m slow`). `ruff` and `mypy --strict` are clean.

### d) Interview questions

**Q1. "Explain AdaIN and why it enables arbitrary style transfer."**
*Model answer:* AdaIN takes content features x and style features y. For each channel it normalises x to zero mean and unit variance, then rescales it with y's standard deviation and shifts it by y's mean. The idea comes from earlier work showing that instance normalisation's affine parameters can encode a style. AdaIN skips learning those parameters and computes them directly from the style image's features. Since nothing in the transfer step is specific to a style, the decoder learns a single general mapping from "features with given statistics" back to an image, and that generalises to unseen styles. The limitation is that only first- and second-order channel statistics transfer. Spatial arrangement and cross-channel correlations (which a Gram matrix captures) are lost, so some structured styles come out weaker.

**Q2. "Why InstanceNorm instead of BatchNorm for style transfer?"**
*Model answer:* BatchNorm normalises with statistics pooled over the whole batch, so the output for one image depends on the other images in its batch, and per-image contrast and style information gets averaged away. Style transfer needs each image's own statistics, which InstanceNorm computes per sample and per channel. It also behaves identically in training and inference, with no running averages and no batch-size dependence, which matters when you serve batch size 1. In our decoder we go further and use no normalisation at all, so we don't erase the statistics AdaIN injected.

**Q3. "You freeze a pretrained encoder. How do you verify in code that it's actually frozen and stays frozen?"**
*Model answer:* There are three failure modes to test. **Gradients:** `requires_grad=False` on every parameter, plus a backward pass asserting that `.grad` is `None` for encoder parameters and set for decoder parameters. **Optimiser:** only pass `decoder.parameters()` to the optimiser. **Mode:** a generic `model.train()` call switches every submodule to training mode. VGG has no dropout or BN up to `relu4_1`, but in general that would change behaviour, so we override `train()` to pin eval and assert `not m.training` for every submodule. In production I'd also checksum the encoder weights before and after training.

---
