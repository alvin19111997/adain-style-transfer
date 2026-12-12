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

## Step 3 — Training Objective and Data Pipeline

### a) What we built and why it matters in production

| File | Role |
|---|---|
| `src/adain/losses.py` | `content_loss`, `style_loss` (mean + std matching over `relu1_1`…`relu4_1`), and the `AdaINLoss` module that returns a `LossBreakdown(total, content, style)`. |
| `src/adain/dataset.py` | `list_images`, `train_transform`, `ImageFolderDataset` (skips corrupt files), `InfiniteSampler`, and `build_loader`. |
| `tests/test_losses.py` | Loss correctness: zero on identical inputs, invariance to spatial shuffles and spatial size, analytic value for a mean shift, style-batch broadcasting, float32 output under bf16 inputs, input validation. |
| `tests/test_gradient_flow.py` | Each loss term reaches every decoder parameter with finite non-zero gradients; the encoder gets none and its weights stay bit-identical; 15 Adam steps lower the loss on a fixed batch. |
| `tests/test_dataset.py` | Recursive discovery and extension filtering, grayscale/RGBA → RGB, crop shape and `[0, 1]` range, corrupt-file recovery, permutation-block sampling, a loader that keeps going past one epoch. |

Step 2 gave us a model. Step 3 gives it something to learn from: a loss that defines "good stylisation", and a data pipeline that can feed 160k iterations without falling over. In production the important parts are the boring ones. One unreadable JPEG among the 80k MS-COCO images must not kill a 10-hour run. The loss must stay numerically stable under mixed precision. And there have to be tests that prove gradients flow where they should, because a silently frozen decoder or an accidentally trainable encoder still "trains" with a falling loss curve and wastes a GPU day before anyone notices.

### b) End-to-end tensor flow

```
data/content/**.jpg                       data/style/**.jpg
      │ list_images (recursive, sorted, extension filter)
      ▼ ImageFolderDataset.__getitem__ → PIL open → .convert("RGB")   (corrupt → log, try next file)
      ▼ train_transform: ToImage → Resize(shorter side = 512) → RandomCrop(256) → float32 / 255
      ▼ DataLoader(sampler=InfiniteSampler, batch_size=8, drop_last=True)
content (8,3,256,256)                     style (8,3,256,256)
      │                                         │
      └────── StyleTransferNet.transfer(content, style) ──────┘
                 t = AdaIN(f(c), f(s))  (8,512,32,32)     style_features: 4 maps (frozen VGG)
                 │
                 ▼ decoder(t) → g(t) (8,3,256,256), unclamped
                 ▼ AdaINLoss.forward(g(t), t, style_features)
                     gen_features = encoder(g(t))        4 maps, gradients flow back through VGG ops
                     L_c = mse(gen.relu4_1, t.detach())                              float32
                     L_s = Σ_i mse(μ(gen_i), μ(s_i)) + mse(σ(gen_i), σ(s_i))          float32
                     total = w_c·L_c + w_s·L_s           (paper: w_c = 1, w_s = 10)
                 ▼ total.backward() → .grad on decoder params only
```

Details worth tracing in the code:
- **Gradients go *through* the frozen encoder.** The encoder has `requires_grad=False` on its weights, but its operations are still differentiable with respect to their *input*. `encoder(g(t))` therefore passes gradients back into the decoder. Freezing weights is not the same as wrapping the call in `torch.no_grad()`; doing the latter on the generated branch would cut the graph and the decoder would never learn. `test_each_loss_term_reaches_every_decoder_parameter` catches exactly that bug.
- **`t.detach()` in `content_loss`.** `t` is a regression target, not a path for gradients. Here it already has no graph (encoder frozen, inputs are data), but the detach makes the contract explicit and keeps it true if someone ever fine-tunes the encoder.
- **Style broadcasting.** `style_loss` accepts a style batch of 1 against N generated images and expands it with `expand_as`, which is a view with no copy. Plain `F.mse_loss` on mismatched shapes would broadcast with only a warning, and on some shapes give a silently wrong reduction.
- **Float32 losses.** Every loss upcasts with `.float()` first. Under autocast the encoder runs in fp16/bf16, and variance computed in half precision underflows or loses most of its digits. The upcast costs almost nothing because the statistics are tiny `(N, C, 1, 1)` tensors.
- **`InfiniteSampler`** yields one full `randperm` after another from a private, seeded generator. Training is counted in iterations (160k), not epochs, so the loop just calls `next()` and never handles `StopIteration` or rebuilds an iterator, which would restart the worker processes. Every block of `len(dataset)` indices is a permutation, so coverage stays uniform whenever training stops.
- **`drop_last=True`** keeps every batch the same shape, so AMP and `cudnn.benchmark` don't re-autotune on a ragged final batch.

### c) Why these choices

- **Mean/std matching vs Gram matrices for the style loss.** Gram matrices (Gatys, Johnson) capture cross-channel correlations and cost O(C²·HW). AdaIN only *transfers* channel means and standard deviations, so a Gram loss would ask the decoder for something its input never contained. Matching μ and σ is consistent with the architecture, costs O(C·HW), and in the paper gives comparable quality. Because it uses only statistics, the loss is invariant to spatial arrangement and image size; two tests assert both properties.
- **AdaIN target `t` vs the content image's features as the content target.** Comparing with `f(c)` would pull the output back towards the original photo and fight the style loss. `t` already has the style statistics and the content layout, so the decoder only has to learn to invert it. This is the paper's key training trick.
- **Several style layers vs only `relu4_1`.** Shallow layers (`relu1_1`, `relu2_1`) carry colour and fine texture, deeper ones carry larger patterns. Using only the bottleneck gives washed-out colours.
- **MSE vs L1 or Euclidean norm.** The paper writes the Euclidean norm; the reference implementation uses `MSELoss`, and MSE's scale does not depend on how many elements there are. That means `style_weight=10` means the same thing at any crop size, which matters for the Step 4 ablation.
- **Skip-and-continue on corrupt images vs raising or pre-validating.** Raising kills long jobs. Pre-validating 80k images costs minutes at every start-up. Lazy skipping with a warning and a bounded retry count (`max_retries`) keeps the run alive and still fails loudly if a whole directory is broken.
- **`torchvision.transforms.v2` vs v1 or a custom resize.** v2 is the maintained API, works on tensors and PIL alike, and `antialias=True` avoids the aliasing artefacts that downscaling large COCO images otherwise produces, which the style loss would happily learn as "texture".
- **Resize to 512 then random crop 256 (paper).** Resizing first keeps a sensible amount of the scene inside each crop. Cropping directly from a 4000-pixel photo would give mostly flat patches. Random crops also act as data augmentation.
- **`persistent_workers` when `num_workers > 0`.** Combined with the infinite sampler, worker processes start once instead of every epoch, which matters a lot on Windows where every worker re-imports torch.

Verification state after Step 3: `uv run pytest` → 91 passed (31 new; the slow ImageNet test is still excluded by default). `ruff check`, `ruff format --check` and `mypy --strict` are clean.

### d) Interview questions

**Q1. "Your encoder is frozen. How do gradients reach the decoder through it, and what bug would stop them?"**
*Model answer:* Freezing sets `requires_grad=False` on the encoder's *parameters*, so autograd skips computing their gradients. The operations themselves (convolutions, ReLUs, pooling) are still differentiable with respect to their inputs, so the gradient of the loss with respect to `g(t)` is computed by backpropagating through the encoder graph, then continues into the decoder. The classic bug is to run the encoder on the generated image inside `torch.no_grad()` or to `.detach()` its output, "because the encoder is frozen". That builds no graph, the loss has no path to the decoder, and either `backward()` errors or, if another term still connects, that term silently stops contributing. I guard against it with a test that turns on one loss term at a time and asserts every decoder parameter gets a finite, non-zero gradient.

**Q2. "Why match channel mean and std instead of using a Gram matrix loss?"**
*Model answer:* It comes down to consistency with the model. AdaIN only injects the per-channel μ and σ of the style features, so that's all the decoder can be expected to reproduce; a Gram loss would penalise cross-channel correlations the architecture never transfers. It's also cheaper, O(C·HW) against O(C²·HW), and invariant to spatial size, which allows content and style crops of different sizes. The trade-off is that correlations between channels are lost, so styles with strongly structured texture are reproduced less faithfully. Later work such as WCT and Avatar-Net addresses that with whitening and colouring of the full covariance.

**Q3. "Training runs 160k iterations over 80k images. How do you design the data loader, and what goes wrong with a naive version?"**
*Model answer:* A naive loop does `for epoch: for batch in loader`. With iteration-based training you end up writing `try: next(it) except StopIteration: it = iter(loader)`, which re-spawns worker processes every epoch and makes resuming from a checkpoint awkward. I use an infinite sampler that yields successive seeded permutations, so one iterator lives for the whole run and the data order is reproducible. Then the failure modes: corrupt or CMYK/grayscale/RGBA images (convert to RGB, skip unreadable files with a log line and a bounded retry), ragged last batches (`drop_last=True`), slow host-to-GPU copies (`pin_memory`), worker start-up cost (`persistent_workers`), and the classic NumPy RNG duplication across forked workers, which I avoid by doing randomness through torch, which seeds each worker differently.

---

## Step 4 — Training Loop, Checkpointing and Ablation Tooling

### a) What we built and why it matters in production

| File | Role |
|---|---|
| `src/adain/train.py` | `Trainer` (one optimisation step, `fit` loop, JSONL metrics, atomic checkpoints with pruning, resume, decoder export), `amp_policy`, `learning_rate_at`, `run_training`, `with_overrides`, and the `adain-train` CLI. |
| `src/adain/ablation.py` | `evaluate`, `alpha_sweep`, `style_weight_sweep`, CSV and Markdown writers, and the `adain-ablate` CLI. |
| `src/adain/dataset.py` | New `eval_transform` and `load_batch`: a deterministic centre-cropped evaluation batch. |
| `tests/test_train.py`, `tests/test_ablation.py` | 26 tests: LR schedule, AMP policy per device, decoder-only updates, gradient clipping, logging/checkpoint cadence, pruning and atomic writes, **resume equals an uninterrupted run**, NaN skipping and abort, end-to-end training plus resume, both CLIs. |

Training is where a portfolio project usually stops being a notebook. A real 160k-iteration run takes hours, so it has to survive pre-emption (spot instances, a laptop going to sleep, an OOM at hour six), give you numbers you can watch while it runs, and leave artifacts that the next steps (ONNX export, the API) can load without knowing anything about training. The ablation turns "it looks stylised" into a table you can defend in an interview: how much content you lose for how much style, as a function of `alpha` at inference and `style_weight` at training.

**Status:** the code is verified on synthetic images on CPU. The actual run on MS-COCO + WikiArt with ImageNet VGG weights (~14 GB of downloads) and the real ablation numbers are still to do, and need a GPU and a working connection.

### b) End-to-end data flow

```
adain-train --style-weight 10 --max-iterations 160000 [--resume]
  │ main → with_overrides(get_settings(), train=..., paths=...)     validated copies of frozen config
  ▼ run_training(settings)
      seed_everything(seed) → network_factory() or StyleTransferNet.from_config   same init per seed
      AdaINLoss(network.encoder, w_c, w_s)
      Trainer(...) → Adam(decoder params only), amp_policy(device), GradScaler
      resume? latest_checkpoint(dir) → load_checkpoint: decoder, optimizer, scaler, iteration, RNG
      build_loader(content_dir, seed = seed + iteration)                 data order does not replay
      build_loader(style_dir,   seed = seed + iteration + 1_000_000_007) decorrelated from content
  ▼ Trainer.fit(iter(content), iter(style), max_iterations)
      loop: step(content, style)
        lr = base / (1 + decay·iteration) → every param_group
        autocast(bf16 | fp16 | off): transfer → decoder → AdaINLoss       losses in float32
        non-finite total? → skip, count, raise after 10 in a row
        scaler.scale(loss) → backward → unscale_ → clip_grad_norm_ → scaler.step → update
      every log_interval:        .item() once → metrics.jsonl line + log line
      every checkpoint_interval: torch.save(tmp) → os.replace → prune to keep_last
  ▼ export_decoder → checkpoints/decoder_final.pth   (state_dict only, for Step 5 ONNX export)

adain-ablate --style-weights 1 5 10 20 --alphas 0 .25 .5 .75 1
  load_batch(content_dir), load_batch(style_dir)   fixed centre crops, same for every run
  for w in weights: run_training(style_weight=w, checkpoint_dir=out/sw_<w>)  shared seed → shared init
                    alpha_sweep: network(c, s, α).clamp(0,1) → encoder
                      content_distance = mse(relu4_1(g), relu4_1(c))       vs ORIGINAL content
                      style_distance   = Σ mean/std mse over 4 layers vs style
  → ablation.csv + ablation.md
```

Details worth tracing:
- **Resume equivalence test.** `test_resume_matches_uninterrupted_run` trains 4 steps straight through, then 2 steps → checkpoint → a *differently initialised* network loads it → 2 more steps, and asserts the decoders are identical. That single test proves the checkpoint carries everything that matters: weights, Adam's moment estimates, the iteration counter that drives the LR schedule, and the RNG. Drop the optimizer state from the checkpoint and it fails immediately.
- **Why the ablation measures against the original content, not `t`.** Training compares with the AdaIN target `t` because that is the regression goal. The ablation asks a user-facing question ("how much of my photo survives?"), so it compares with `f(c)` and scores the clamped image the API will actually return.
- **Metrics stay on the GPU between log lines.** `step` returns detached tensors; `.item()` (which forces a GPU→CPU sync) runs only every `log_interval` steps. The one per-step sync is the `isfinite` guard.
- **NaN is written as `null`.** `json.dumps(allow_nan=False)` would refuse NaN, and Python's default writes `NaN`, which is not valid JSON and breaks `jq`, pandas and most log shippers.

### c) Why these choices

- **bf16 without a scaler vs fp16 with GradScaler.** fp16 has 5 exponent bits, so small gradients underflow to zero and you need dynamic loss scaling. bf16 has float32's 8 exponent bits (less mantissa), so it doesn't underflow and needs no scaler. `amp_policy` picks bf16 on Ampere+ GPUs, falls back to fp16 + scaler on older ones, and turns AMP off on CPU/MPS where autocast for convolutions is slow or patchy. The losses are upcast to float32 regardless (Step 3).
- **`torch.save` to a temp file then `os.replace` vs saving in place.** A crash mid-write leaves a truncated checkpoint. If that was your only one, the run is lost. `os.replace` is atomic on the same filesystem on both POSIX and Windows, so the checkpoint file is always either the old complete one or the new complete one.
- **Keep the last N checkpoints vs only one or all.** One file has no fallback if it turns out to be corrupt or from a diverged run; keeping all fills the disk (each is ~40 MB with Adam state). `keep_last=3` is the usual compromise.
- **Checkpoint only the decoder vs the whole network.** The encoder is frozen and rebuilt from ImageNet weights, so saving it would add 50+ MB per checkpoint and nothing else.
- **JSONL metrics vs TensorBoard or W&B.** No extra dependency or account, append-only (safe across resumes), one `pandas.read_json(lines=True)` away from a plot, and trivial to ship to any log system. TensorBoard or W&B can be added later as a sink without touching the loop.
- **Iteration-based schedule and inverse-time LR decay.** Matches the reference implementation (`lr / (1 + 5e-5·i)`), so results are comparable with the paper. Counting skipped NaN steps as iterations keeps the LR schedule and resume offsets consistent.
- **Skip-then-abort on non-finite losses vs crash immediately or ignore.** A single NaN batch (one bad image, a transient overflow) shouldn't kill an hours-long run, but a model that has actually diverged should stop instead of burning GPU time. Ten consecutive non-finite losses is the line.
- **`network_factory` and `with_overrides` instead of globals.** Tests inject a tiny random-weight network and temp directories; the ablation creates per-run settings without mutating the frozen config; and `with_overrides` re-validates, so `crop_size > image_size` is rejected even when set from the CLI.
- **Same seed for every ablation run.** All decoders start from identical weights and see the same data order, so a difference in the table comes from `style_weight`, not from luck.

**Running it for real (Kaggle).** `notebooks/kaggle_train.ipynb` plus `docs/kaggle_training.md` turn the full run into one *Save & Run All* on a free Kaggle GPU, with COCO and WikiArt attached as Kaggle datasets so nothing large crosses your own connection. The notebook clones the private repo with a read-only fine-grained token from Kaggle Secrets (the token never appears in a cell, an output or the git remote: the clone runs with captured output, the variable is deleted and the remote URL is reset), installs the package with `--no-deps` so Kaggle's CUDA build of torch is kept, then calls the same `adain-train --resume` and `adain-ablate` entry points the tests cover. That last point matters: the notebook contains no training logic of its own, so what runs on the GPU is exactly what CI verified. The ablation evaluates on COCO **val2017** via the new `--eval-content-dir` flag, and `adain-ablate` logs a warning whenever evaluation images overlap the training folders. `tests/test_notebook.py` parses every code cell and checks that no outputs or tokens are committed.

Verification state after Step 4 (code): `uv run pytest` → 121 passed (30 new). `ruff check`, `ruff format --check` and `mypy --strict` are clean. Real training run and ablation numbers: pending.

### d) Interview questions

**Q1. "Your training job got pre-empted at iteration 90k. Walk me through what makes resume correct, and how you'd prove it."**
*Model answer:* A checkpoint needs everything that affects future updates, not just the weights: the decoder's `state_dict`, the optimizer state (Adam's first and second moments; without them the first few hundred steps after resume behave like a fresh start with the wrong effective step size), the GradScaler state if using fp16, the iteration counter (it drives the LR schedule), and the RNG state. The data pipeline must also not replay epoch one, so I offset the sampler seed by the restored iteration. The write is atomic (temp file + `os.replace`) so a crash during saving can't corrupt the only checkpoint, and I keep the last few. To prove it, I have a test that trains N steps continuously and N/2 + checkpoint + load + N/2 from a differently initialised model, and asserts the weights are identical. That test fails the moment any piece of state is missing.

**Q2. "fp16 vs bf16 for mixed-precision training — what's the difference and when do you need a GradScaler?"**
*Model answer:* Both are 16-bit, but fp16 spends its bits on mantissa (10 bits) with only 5 exponent bits, so its range tops out around 65k and small values underflow; bf16 keeps float32's 8-bit exponent with 7 mantissa bits, so it has the same range and less precision. With fp16, small gradients flush to zero, so you multiply the loss by a large scale before backward and unscale before the optimizer step; GradScaler does this dynamically and skips steps that overflow. bf16 doesn't need that. In practice: bf16 on A100/H100/RTX 30xx and newer, fp16 + GradScaler on V100/T4. Reductions like variance or softmax denominators should still run in float32, which is why my losses upcast. And if you clip gradients with a scaler, you must `unscale_` first or you're clipping the scaled values.

**Q3. "How would you design an ablation for the content–style trade-off, and what would make you distrust the results?"**
*Model answer:* Two knobs: `style_weight` at training and `alpha` at inference. I train one decoder per weight from the same seed, so initialisation and data order are identical, then sweep alpha on a fixed held-out batch for each, and measure content distance to the original photo's features and style distance to the style statistics, on clamped outputs as served. I'd plot it as a trade-off curve, not pick a single number. I'd distrust it if runs are too short to converge (curves should flatten in `metrics.jsonl`), if there's one seed only (I'd repeat with 2–3 seeds and show spread), if the eval set overlaps training, or if the metric is the same one being optimised, since a perceptual-loss score rewards whatever the loss rewards. So I'd also include a small human preference check or a separate metric like LPIPS or SSIM to the content image.

---

## Step 5 — ONNX Export and PyTorch vs ONNX Runtime Benchmark

### a) What we built and why it matters in production

| File | Role |
|---|---|
| `src/adain/export_onnx.py` | `ServingGraph` (alpha as a tensor input, output clamped), `export_onnx` (dynamic axes, atomic write, `onnx.checker`), `load_session`, `run_session`, `verify_onnx` (PyTorch vs ORT parity over shapes and alphas), `build_network`, `adain-export` CLI. |
| `src/adain/benchmark.py` | `time_callable`, `summarize` (p50/p95/mean/throughput), cross-platform `current_rss_bytes`/`peak_rss_bytes`, `run_spec` (one measurement), `run_benchmark` (one spawned process per backend × size), Markdown/JSON writers, `adain-benchmark` CLI. |
| `tests/test_export_onnx.py`, `tests/test_benchmark.py` | 15 tests: valid model and atomic write, symbolic dynamic dims, parity < 1e-4 on two shapes × three alphas, mismatch detection, runtime alpha and clamping, style broadcasting, CLI loads trained decoder weights into the graph, latency statistics, fake-clock timing, RSS readings, in-process and isolated benchmark runs. |

ONNX is the hand-off point between "research code" and "something you can deploy". The API in Step 6 will load one `.onnx` file with ONNX Runtime: no PyTorch in the serving image (about 1.5 GB smaller), the same file runs on CPU, CUDA, DirectML or mobile runtimes, and the graph is frozen, so nobody can accidentally change model behaviour by editing Python. The benchmark gives an evidence-based answer to "is the conversion worth it?", instead of the usual unmeasured claim that ONNX is faster.

### b) End-to-end flow

```
adain-export --decoder checkpoints/decoder_final.pth
  build_network → StyleTransferNet.from_config + decoder.load_state_dict
  export_onnx(network, artifacts/adain.onnx, opset=17)
    ServingGraph.forward(content, style, alpha)            alpha is a (1,) tensor INPUT
      encode(content), encode(style) → adaptive_instance_norm
      w = alpha.clamp(0,1) → w·t + (1−w)·f(c) → decoder → clamp(0,1)
    torch.onnx.export(dynamo=False, dynamic_axes=batch/H/W for content, style, output)
    write adain.onnx.tmp → onnx.checker.check_model(full_check) → os.replace
  verify_onnx: for (256×256), (320×192) × alpha {0, .5, 1}:
    PyTorch ServingGraph vs ORT session → max |Δ| must be ≤ 1e-4         (got ~7e-8)

adain-benchmark --sizes 256 512 --runs 20
  parent: save full state_dict → weights.pt ; export → adain.onnx          identical weights
  for size, backend: spawn a fresh process → run_spec
    rss0 (after imports) → load model → rss_loaded → warmup → 20 timed calls → peak RSS
      pytorch:     build on meta device → load_state_dict(assign=True) → inference_mode
      onnxruntime: SessionOptions(ORT_ENABLE_ALL, intra_op_threads = same as torch)
  → benchmark.json + benchmark.md (speed-up = torch p50 / backend p50)
```

**Measured on this machine** (AMD Ryzen 7 5800X, 8 threads for both runtimes, batch 1, random weights, which don't change the compute):

| backend | size | p50 ms | p95 ms | img/s | model MB | peak MB | speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 256 | 266.5 | 283.6 | 3.77 | 28 | 165 | 1.00x |
| ONNX Runtime | 256 | 221.3 | 283.9 | 4.62 | 38 | 153 | 1.20x |
| PyTorch FP32 | 512 | 1311.2 | 1327.4 | 0.77 | 28 | 414 | 1.00x |
| ONNX Runtime | 512 | 1152.6 | 1232.1 | 0.86 | 36 | 480 | 1.14x |

At 64 px the gap was 1.37x. Reading the table honestly:
- **The speed-up shrinks as images grow.** At small sizes a good share of PyTorch's time is per-op Python and dispatch overhead, which ORT removes. At 512 px the time is dominated by the convolutions themselves, and both runtimes call highly tuned CPU kernels, so there is less left to win. ORT's graph fusions (conv + ReLU, constant folding of the normalisation) give the remaining ~15%.
- **ORT's peak memory is higher at 512 px.** Its CPU memory arena keeps freed buffers for reuse, trading memory for fewer allocations. `enable_cpu_mem_arena=False` lowers the peak at some latency cost; for a server with many concurrent requests the arena is usually the right default.
- **This is a CPU, batch-1, single-request measurement.** It says nothing yet about throughput under concurrency, GPU execution or quantised models.

### c) Why these choices

- **`alpha` as a graph input vs one export per alpha or a constant.** Tracing turns a Python float into a constant, so a naive export bakes `alpha=1.0` into the graph and the UI slider in Step 6 would do nothing. As a `(1,)` tensor input it is a live value, clamped inside the graph so a bad client value can't produce garbage.
- **Clamp inside the graph.** Training keeps the output unclamped (Step 2). Serving always clamps, so it belongs in the served artifact, not in every client.
- **Dynamic axes for batch, height and width.** Users upload any aspect ratio, and the style batch is its own axis so one style can broadcast across a batch of content images. `verify_onnx` checks two different shapes and a content batch of 2 with a style batch of 1, because an export can pass at the tracing shape and silently fail at others.
- **Legacy TorchScript exporter (`dynamo=False`) vs the new `torch.export`-based exporter.** Since PyTorch 2.9 the dynamo exporter is the default, and it is the long-term path. It needs the `onnxscript` package, which is not in our lock, and on this connection every new dependency costs real time. The legacy exporter handles this model's ops (reflection pad, nearest upsample, ceil-mode pooling, instance statistics) correctly, parity is ~1e-7, and the deprecation warning is left visible in the test output on purpose. Migrating is a small, separate change.
- **Opset 17.** Modern enough for every op here, and supported by every ONNX Runtime from the last few years, including mobile and web builds.
- **ONNX Runtime vs TorchScript or `torch.compile`.** TorchScript is deprecated; `torch.compile` speeds up PyTorch but still ships PyTorch. ORT gives a small, PyTorch-free serving image and the same model on several hardware back-ends. TensorRT or OpenVINO would be faster still on their own hardware, at the cost of portability.
- **Atomic write and `onnx.checker(full_check=True)` before replacing.** A half-written or invalid model can never land at the path the API loads.
- **One spawned process per measurement.** The OS tracks peak resident memory per process and never lowers it, so measuring two backends in one process would attribute one backend's peak to the other. Spawning (not forking) also gives each run a clean thread pool.
- **Meta-device construction for the PyTorch side.** `VGGEncoder(weights=None)` builds the whole torchvision VGG-19 before truncating it, including about 120M classifier parameters. Built normally, that transient ~500 MB allocation would show up in PyTorch's peak and make the comparison unfair. On the `meta` device no memory is allocated, and `load_state_dict(assign=True)` attaches the real tensors.
- **Same thread count, warm-up, p50/p95 rather than mean only.** Unequal thread pools are the most common way benchmarks lie. Warm-up excludes one-off costs (allocator growth, kernel selection). The median is robust to the odd OS hiccup, and p95 is what users feel.

Verification state after Step 5: `uv run pytest` → 136 passed (15 new). `ruff check`, `ruff format --check` and `mypy --strict` are clean. The ONNX tests skip automatically when the `export` extra is not installed.

### d) Interview questions

**Q1. "How do you know your ONNX export is correct?"**
*Model answer:* Three layers. Structural: `onnx.checker` with `full_check`, so shape inference runs over the whole graph. Numerical: run the PyTorch module and the ONNX Runtime session on the same inputs and assert a max absolute difference (here ≤ 1e-4; we see ~7e-8). Coverage: do that at several input shapes, not just the one used for tracing, and over the runtime inputs that matter, here alpha 0, 0.5 and 1 and a style batch that broadcasts. Tracing records one execution path, so data-dependent Python control flow or a shape baked in as a constant passes at the trace shape and breaks elsewhere. I also test that the trained weights actually ended up in the graph, by comparing an initializer with the decoder's first conv weight, and that the alpha input really changes the output.

**Q2. "You converted to ONNX and only got 1.15x. Why so little, and how would you get more?"**
*Model answer:* This model is convolution-bound at real image sizes, and PyTorch's eager CPU path already calls optimised conv kernels, so ORT's wins are fusion and removing Python and dispatch overhead. That is why the gap is 1.37x at 64 px but 1.14x at 512 px. To go further: quantise to INT8 (dynamic quantisation does little for convs; static quantisation with a calibration set of real images, then re-check visual quality and the style/content distances from the Step 4 ablation); use a GPU execution provider with FP16; cap the input size, since cost grows with pixel count; or use a hardware-specific runtime (TensorRT, OpenVINO). And measure the metric that matters for the product: p95 under concurrent load, not batch-1 median.

**Q3. "How do you benchmark inference latency and memory without fooling yourself?"**
*Model answer:* Same weights, same inputs, same thread counts for both runtimes. Warm up before timing so first-call costs (allocations, kernel autotuning, lazy init) don't count. Report percentiles (p50 and p95) and throughput, not one mean. Use a monotonic high-resolution clock, and on GPU synchronise before reading it. For memory, peak resident set size is per-process and only goes up, so isolate each measurement in a fresh process, take a baseline after imports, and avoid construction paths that allocate transiently (here: building VGG on the meta device). Record the hardware and software versions with the results. Finally, a single-request benchmark is a starting point; production questions need a load test with concurrent requests.

---

## Step 6 — FastAPI Service, Alpha-Slider UI and Docker for Hugging Face Spaces

### a) What we built and why it matters in production

| File | Role |
|---|---|
| `src/adain/inference.py` | **Torch-free** serving core: `load_session` (checks the model signature), `run_onnx`, `decode_image` (pixel budget checked before decoding, EXIF rotation), `fit_within` (longest side, multiples of 8), `to_array`/`to_image`, `preserve_color`, `encode_png`, and `StylizerEngine`. |
| `src/adain/app.py` | `create_app` factory: `GET /` (UI), `GET /health`, `POST /api/stylize` (multipart in, PNG or JSON out), typed error envelope, concurrency limit with queue timeout, degraded mode without a model. |
| `src/adain/static/index.html` | Single-file responsive UI: two drop zones with previews, debounced alpha slider, keep-colours toggle, output size, latency, download. Light and dark themes, no build step. |
| `Dockerfile`, `.dockerignore`, `requirements/serve.txt`, `scripts/export_serve_requirements.py` | Two-stage, non-root image on port 7860 with ONNX Runtime and no PyTorch; serving dependencies pinned from `uv.lock` by a script. |
| `docs/huggingface_space.md` | Local run, Docker run, Space creation (front matter, Git LFS for the model), configuration variables. |
| `src/adain/config.py` | `InferenceConfig` gains `max_upload_pixels`, `max_concurrency`, `queue_timeout_s`, `onnx_threads`; the default backend is now ONNX. |
| `tests/test_inference.py`, `test_app.py`, `test_serving_assets.py` | 36 tests: decoding, EXIF, pixel and byte limits, resizing rules, lossless conversions, colour preservation, engine I/O, signature check, **no torch import on the serving path**, every endpoint and error code, busy/503, lifespan loading, OpenAPI, requirements in sync with the lock, Dockerfile and UI shape. |

This is the part a hiring manager clicks. It is also where most portfolio projects quietly fall over: a 10 MB phone photo, a `.heic` renamed to `.png`, two people dragging the slider at once, or a container that ships 2 GB of PyTorch to run a 27 MB model. The service is built so each of those has a defined answer: a 413, a 400, a queue with a 503 after a timeout, and a slim image.

**Status:** the service, UI and image definition are done and tested, and I ran the real server and drove the UI in a browser (desktop and a 375 px phone viewport): health OK, a 320×240 stylisation in ~0.5 s, the slider re-rendering with debounce. Two things are not verified yet: `docker build` (Docker is not installed on this machine) and the actual Space deployment, which needs the trained model from Step 4.

### b) End-to-end request flow

```
browser (index.html)
  choose content + style → previews (object URLs, nothing uploaded yet)
  slider input → 250 ms debounce → abort in-flight request → FormData POST api/stylize
       │  relative URL, so it works under the Space's sub-path proxy
       ▼
uvicorn → FastAPI create_app()            lifespan: StylizerEngine.from_path(artifacts/adain.onnx)
  POST /api/stylize  (sync def → runs in the threadpool, so the event loop never blocks)
    StyleTransferParams(alpha, preserve_color, max_side ≤ max_image_side)   → 422 invalid_parameters
    engine loaded?                                                           → 503 model_unavailable
    _read_upload: content-type allow-list → 415 ; read(limit+1) > limit → 413 ; empty → 400
    slots.acquire(timeout=queue_timeout_s)                                   → 503 busy
    StylizerEngine.stylize
      decode_image: header-only size check vs max_pixels → 413 ; decode → 400 ; exif_transpose → RGB
      fit_within(max_side): LANCZOS downscale, sides floored to multiples of 8
      to_array → (1,3,H,W) float32 → ONNX Runtime session.run(content, style, alpha)
      to_image (clip, round) → preserve_color? (Y from output, CbCr from content) → PNG
    slots.release() (finally)
  ← image/png + X-Latency-Ms + X-Image-Size      or JSON StyleTransferResult with base64
```

Details worth tracing:
- **Pixel budget before decoding.** `Image.open` reads only the header, so a 20,000 × 20,000 "decompression bomb" is rejected from its declared size before Pillow allocates 1.6 GB for it. The byte limit and the pixel limit protect against different attacks: a tiny PNG can declare enormous dimensions.
- **Multiples of 8.** The encoder downsamples by 8 with ceil-mode pooling and the decoder upsamples by 8, so a 100-pixel side would come back as 104. Flooring to a multiple of 8 makes the output exactly the processed size.
- **`create_app` factory and dependency injection.** Tests pass a ready `StylizerEngine` (or none) and their own `Settings`; production runs `uvicorn adain.app:create_app --factory`, which loads the model in the lifespan hook. No module-level globals, so every test gets a fresh app.
- **Torch-free import path.** `test_serving_modules_do_not_import_torch` imports `adain.app` in a fresh interpreter and asserts `torch` never appears in `sys.modules`. ONNX session helpers moved from `export_onnx.py` (which needs torch) into `inference.py` for exactly this reason. Without the test, one stray import would silently put PyTorch back into the image.

### c) Why these choices

- **ONNX Runtime in the image, no PyTorch.** The CPU wheel of torch plus torchvision is around 1 GB installed, ONNX Runtime about 50 MB. Smaller images build, push and cold-start faster on Spaces, and the attack surface is smaller. Step 5 showed ORT is also somewhat faster.
- **Pinned `requirements/serve.txt` generated from `uv.lock`.** The package's own dependency list includes torch (needed for training), so the image installs serving dependencies from an explicit, pinned list and the package itself with `--no-deps`. Generating the list from the lock, with a test that fails on drift, gives reproducible builds without maintaining versions by hand.
- **Sync endpoint + bounded semaphore vs `async def` + unbounded.** Inference is CPU-bound; inside `async def` it would block the event loop and stall `/health`. As a sync endpoint it runs in Starlette's threadpool, and ONNX Runtime releases the GIL while it computes. The semaphore caps concurrent stylisations (each can use hundreds of MB at 1024 px) and turns overload into a fast 503 with a retryable code instead of an out-of-memory crash.
- **Degraded mode instead of crashing at startup.** Without a model the container still starts, `/health` says `degraded`, and stylisation returns 503 `model_unavailable`. That makes a broken deployment debuggable from the outside, which matters on a platform where you only see logs.
- **Typed error envelope.** Every failure returns `{"detail", "code"}` with a stable machine-readable `code`, documented in OpenAPI. The UI shows `detail`; a client can branch on `code`.
- **PNG response by default, JSON+base64 optional.** Binary PNG is ~33% smaller than base64 and the browser can display it straight from a blob URL. JSON exists for clients that want metadata and the image in one body.
- **Vanilla single-file UI.** No Node toolchain, no bundle, served from the package itself. Debounce plus `AbortController` means dragging the slider sends a handful of requests, and a stale response can never overwrite a newer one.
- **Colour preservation in YCbCr.** Keeping the stylised luminance and the content's chrominance is the cheap variant of the paper's colour-control idea: no retraining, a few milliseconds, and the photo keeps its palette while taking on the texture.
- **Two-stage Dockerfile, non-root UID 1000, port 7860, HEALTHCHECK.** The build stage creates a wheel so the runtime stage needs no build tools or source tree. Hugging Face Spaces runs containers as UID 1000 and routes to port 7860. The healthcheck uses Python's standard library, so no `curl` is installed.

Verification state after Step 6: `uv run pytest` → 172 passed (36 new). `ruff check`, `ruff format --check` and `mypy --strict` are clean. Real server and UI exercised in a browser. Not verified here: `docker build` (no Docker on this machine) and the Space deployment (needs the trained model).

### d) Interview questions

**Q1. "Your image API works in testing. What breaks when real users hit it, and how did you guard against it?"**
*Model answer:* Inputs and load. Inputs: wrong formats (content-type allow-list, then decoding errors become a 400 rather than a 500), huge files (byte limit read as `limit + 1` so we never buffer more than needed), decompression bombs (pixel count checked from the header before decoding), phone photos rotated by EXIF (`exif_transpose`), RGBA or palette images (convert to RGB), and odd dimensions (resize to multiples of 8 so the output size is exact). Load: CPU-bound inference must not block the event loop (sync endpoint in the threadpool), and memory grows with concurrent large images, so a semaphore caps concurrency and returns a 503 `busy` after a queue timeout. Plus a degraded mode and a health endpoint so failures are visible, and a stable error code on every response so clients can retry the right things.

**Q2. "How do you keep the serving container small and reproducible when training needs PyTorch?"**
*Model answer:* Separate the training and serving dependency sets and enforce the boundary. Serving goes through ONNX, so the serving code path imports only NumPy, Pillow, ONNX Runtime and FastAPI; a test imports the app in a fresh interpreter and fails if torch is loaded. The image installs a pinned requirements file generated from the lock file (only the serving closure), then the package with `--no-deps`. A second test fails if the generated file drifts from the lock. Multi-stage build, slim base, non-root user, no compilers in the final stage. Result: tens of MB of runtime dependencies instead of a gigabyte, and the same versions as CI.

**Q3. "Why `def` and not `async def` for the inference endpoint? Wouldn't async be faster?"**
*Model answer:* Async helps when a request spends its time waiting on I/O. Inference spends its time on the CPU. Inside an `async def`, a 500 ms model call blocks the event loop, so every other request, including health checks, waits behind it. A plain `def` endpoint runs in a worker thread, and ONNX Runtime releases the GIL during computation, so several requests can make progress on multiple cores while the loop stays responsive. You still need to bound concurrency, because the threadpool is large and each inference uses real memory; that's the semaphore. To scale beyond one machine you add replicas behind a load balancer, or move to a dedicated inference server with dynamic batching.

---

## Step 4 (fix) — Held-Out Style Split and the Kaggle Import Bug

### a) What we built and why it matters in production

The first full Kaggle run (Version 2) trained the decoder for 21,190 iterations and finished all
four ablation runs, then failed on the alpha-grid cell with `No module named 'adain'`, so
`adain_results.zip` was never written. The ablation also logged that its evaluation images
overlapped the training set: the notebook passed held-out content (`val2017`) but no
held-out style folder, so the style distances were measured on paintings the decoder had
trained on. Both are classic production failures: a pipeline that dies in its last stage after
five hours of compute, and an evaluation that silently leaks training data and reports
optimistic numbers.

The fix adds `link_sample` and `overlapping_images` to `adain.dataset`, makes the ablation's
leak check compare real files instead of folder names, gives the notebook a held-out WikiArt
split, makes the kernel import the package it just installed, and lets a rerun reuse the trained
decoder from an earlier version's output.

### b) End-to-end data flow

1. Cell 3 sets the dataset roots, the sample sizes (10,167 content, 8,476 style, 8 held-out) and
   points `ADAIN_PATHS__CONTENT_DIR` / `ADAIN_PATHS__STYLE_DIR` at `/tmp/adain_split/...`.
2. Cell 5 runs `pip install -e` in a subprocess, then `sys.path.insert(0, REPO_DIR / "src")`.
   An editable install registers its import hook through a `.pth` file, and `.pth` files are
   read only when the interpreter starts, so the already-running Jupyter kernel never saw it.
   The `!adain-train` and `!adain-ablate` commands worked because each starts a new process.
3. Cell 6 calls `link_sample(source, destination, count, seed=42)`: `list_images` lists the
   candidates in sorted order, `random.Random(seed).sample` picks `count` of them, and each is
   symlinked as `<index><suffix>`. The held-out style call passes `exclude=train_style`, so its
   candidates never include a training painting. `overlapping_images` (a set intersection of
   resolved paths) asserts the split is disjoint before any GPU time is spent.
4. If an earlier version's output is attached, cell 6 copies its `checkpoints/` folder into
   `/kaggle/working`; `adain-train --resume` then loads the 21,190-iteration checkpoint, the
   loop condition `iteration < max_iterations` is already false, and only
   `decoder_final.pth` is re-exported.
5. `adain-ablate --eval-content-dir val2017 --eval-style-dir /tmp/adain_split/eval_style`
   trains one decoder per style weight and evaluates every alpha on held-out pairs.
   `ablation.main` now calls `overlapping_images(eval_dir, train_dir)` for content and style and
   warns with the number of shared images.
6. The alpha-grid cell loads `decoder_final.pth` with `weights_only=True`, stylises held-out
   content with held-out style, and the last cell zips everything.

### c) Why these choices

- **Symlinked samples over copies or file lists:** zero extra disk on Kaggle's 20 GB working
  volume, any tool that takes a folder (`list_images`, the CLI) works unchanged, and the
  `<index><suffix>` names make a rerun idempotent and detectably wrong if the seed changes.
- **Seeded `random.Random` over `torch.randperm` or hashing:** stdlib, independent of the
  global RNG state, and identical across machines for the same sorted candidate list.
- **Comparing resolved paths over comparing folder names:** the old check missed a leak through
  a symlink folder and flagged a false leak when two folders were disjoint. Resolving symlinks
  answers the real question: is the same file in both sets.
- **`sys.path.insert` over restarting the kernel or `site.addsitedir`:** a committed Kaggle run
  cannot restart its kernel mid-run, and `src/` is exactly where the editable install points.
- **Reusing checkpoints over retraining:** the trained weights do not depend on the evaluation
  split, so only the 1.5-hour ablation needs to run again, not the 3.8-hour training.

### d) Interview questions

**Q1. "Your evaluation set shares images with your training set. What goes wrong and how do you detect it?"**
*Model answer:* Metrics become optimistic because the model is scored on data it has fitted, so you can no longer compare configurations honestly or predict real-world quality. Detect it by intersecting stable identities (resolved paths, content hashes, or record IDs), not folder names, and fail or warn loudly before training starts. For near-duplicates, compare perceptual hashes or embeddings.

**Q2. "Why did `!pip install -e .` work for shell commands but `import adain` fail in the same notebook?"**
*Model answer:* `pip` ran in a subprocess and installed a `.pth` import hook into site-packages. `.pth` files are processed by `site` only at interpreter start-up, so the running kernel's `sys.path` was unchanged, while each `!adain-*` command started a fresh interpreter that read the hook. Fix: add the source root to `sys.path`, call `importlib.invalidate_caches()`, or restart the kernel.

**Q3. "A five-hour GPU job fails in its last cell. How do you design pipelines so that costs little?"**
*Model answer:* Checkpoint on a fixed interval and at the end, write each stage's outputs to durable storage as soon as they exist, make every stage resumable and idempotent (here: `--resume`, seeded symlink splits, reusing an earlier run's checkpoints), and run the cheap, failure-prone stages (imports, paths, splits) first so they fail in seconds, not hours.

---

## Step 4 (results) — What the Training Run and the Ablation Showed

### a) What we built and why it matters in production

Kaggle Version 2 trained the decoder; Version 3 reused it and reran the ablation on held-out
images, producing `adain_results.zip`. The numbers and images now live in `docs/results/` and
the README. In production this is the evidence step: a model is only as credible as the
evaluation behind it, and an interviewer will ask what you measured, on what data, and what
you would change.

### b) End-to-end data flow

1. `adain-train` logged one row per 200 iterations to `checkpoints/metrics.jsonl` (loss,
   content and style loss, gradient norm, learning rate, it/s, skipped fp16 steps). Cell 9
   plots it as `loss_curves.png` on a log scale.
2. Averaged over the first and last 2,000 iterations: total loss 20.6 → 9.7, content loss
   10.0 → 5.5, style loss 2.1 → 0.84. No fp16 step was skipped by the `GradScaler`. Each logged
   value is a single batch of 4, so the curve is noisy; a moving average or a fixed validation
   batch would give a cleaner signal.
3. `adain-ablate` trained four decoders (style weight 1, 5, 10, 20) for 2,000 iterations each,
   then `alpha_sweep` scored 8 held-out pairs at five alphas through `evaluate`, which clamps
   outputs to `[0, 1]` exactly as the API does. `write_csv` and `format_markdown` wrote
   `ablation.csv` and `ablation.md`.
4. At alpha 1, style distance was 2.53 / 2.08 / 2.25 / 2.32 for weights 1 / 5 / 10 / 20, while
   content distance rose steadily from 10.0 to 21.7. Within each decoder, lowering alpha
   moves style distance up smoothly (for weight 5: 2.08 → 4.72 from alpha 1 to 0), which is
   the slider working as designed.
5. The alpha grid stylises 4 held-out photos with 4 held-out paintings at alphas 0.25–1.0.

### c) Why these choices

- **Held-out style images over training paintings:** the first ablation, scored on training
  paintings, gave lower (better-looking) style distances, for example 2.40 instead of 2.53 for
  weight 1. It also ranked the settings the other way round: on training paintings weight 20
  looked best (2.03), on held-out paintings weight 5 is best (2.08) and 20 is worse (2.32).
  The leak did not only inflate the numbers, it would have picked the wrong setting.
- **Style weight 5 for the main run:** it gives the lowest held-out style distance at a
  content cost well below weights 10 and 20. It also matches the reference course.
- **Perceptual distances over pixel metrics:** style transfer has no ground-truth output, so
  PSNR or SSIM against the photo would reward doing nothing. Distances in VGG feature space
  measure what the losses optimise, though they still need human judgement on the images.
- **Short ablation runs over full runs per setting:** four full runs would cost 15 GPU hours;
  2,000 iterations from a shared seed is enough to rank settings, with the caveat that rankings
  can shift with longer training.

### d) Interview questions

**Q1. "There is no ground-truth output in style transfer. How did you evaluate the model?"**
*Model answer:* Two complementary ways. Quantitatively, perceptual distances in the frozen
VGG-19 feature space: content distance as the `relu4_1` MSE between output and photo features,
style distance as the mean/std mismatch across four layers against the painting, both on
held-out photos and paintings the decoder never trained on. They let me compare settings and
show the alpha trade-off is monotone. Qualitatively, a fixed grid of held-out pairs at several
alphas, because the metric is the training objective and can be gamed. In a product I would add
a small human preference study and latency/size budgets, since users judge the picture, not the
loss.

**Q2. "Your loss curve is very noisy. Is training unstable?"**
*Model answer:* Not necessarily. Each point is the loss of a single batch of 4 random
photo/painting pairs, and pairs differ a lot in difficulty, so per-batch loss has high
variance. The trend is clear when averaged: total loss halves between the first and last 2k
iterations, the gradient scaler never skipped a step and the gradient norm fell. To make it
readable I would log an exponential moving average and evaluate a fixed validation batch every
N steps. Real instability looks different: NaNs, skipped fp16 steps, exploding gradient norms
or a loss that trends upward.

**Q3. "Why does a higher style weight not give a lower style distance?"**
*Model answer:* Because the distance is measured on unseen paintings. Raising the weight from
1 to 5 makes the decoder match style statistics more closely, and that carries over to new
paintings. Past 5 it keeps losing content (distance 16.6 → 21.7) without gaining style on
held-out paintings, while on the training paintings weight 20 scored best: a sign that the
extra style pressure fits the training styles rather than style in general. Each run was only
2,000 iterations on 8 pairs, so the optimum could move with longer training, but the decision
rule is right: choose on held-out data and look at the trade-off curve, not one number.

## Step 6 — Shipping It: FastAPI Service, Brushstroke UI and In-Browser Deployment

### a) What we built and why it matters in production

The trained model now reaches users two ways. The FastAPI service (`adain.app`) serves the
Brushstroke UI, `POST /api/stylize` and `GET /health` from a torch-free Docker image. The
deployed demo goes one step further: `web/` runs the same ONNX model inside the visitor's
browser with ONNX Runtime Web, hosted as a free static Hugging Face Space at
https://huggingface.co/spaces/reuben1997/brushstroke. When Hugging Face moved Docker Spaces
behind a paid plan, moving inference to the client turned a blocked deployment into a free one
with zero server cost, no cold starts and complete privacy: photos never leave the device.
Choosing where inference runs (server GPU, server CPU, edge, browser) is a core AI engineering
decision, and this project now demonstrates two of them on the same artifact.

### b) End-to-end data flow

1. `adain-export` traces `StyleTransferNet` (VGG-19 encoder to `relu4_1`, AdaIN, decoder) into
   one ONNX graph (opset 17) with inputs `content (1,3,H,W)`, `style (1,3,H',W')`,
   `alpha (1)` and output `stylized`, and checks it against PyTorch.
2. `scripts/build_space.py` copies `web/index.html`, `web/brushstroke.js`, the model, the
   example images and `deploy/space/README.md` (`sdk: static`) into the Space folder.
3. In the browser, `index.html` loads `ort.wasm.min.js` from jsDelivr (version-pinned, with a
   subresource-integrity hash), points `ort.env.wasm.wasmPaths` at the same CDN version and
   turns on `proxy`, so inference runs in a Web Worker and the page stays responsive.
4. `Stylizer.load` streams `adain.onnx` with `fetchWithProgress` (the status pill shows the
   percentage), creates a WASM `InferenceSession` and checks the input/output names.
5. A picked file becomes an `ImageBitmap` (`imageOrientation: "from-image"` applies EXIF
   rotation). `fitSize` applies the server's `fit_within` rule (longest side at most
   `maxSide`, both sides multiples of 8, because the decoder upsamples by 8), `rasterize`
   resamples on an `OffscreenCanvas`, and `toPlanar` converts RGBA bytes to a CHW float32
   tensor in `[0, 1]`.
6. `session.run` returns `stylized`; `fromPlanar` clamps and rounds to RGBA;
   `preserveColor` optionally keeps the stylised luma (BT.601) and the content's Cb/Cr, as
   Pillow's `YCbCr` mode does on the server. The result is encoded to PNG for the compare
   view and the download link.
7. Calls go through a promise queue in `Stylizer` (a session runs one call at a time), and the
   page coalesces slider changes so only the latest settings run after a busy call.

### c) Why these choices

- **Client-side WASM over a paid GPU or CPU server:** the decoder plus VGG to `relu4_1` is
  28 MB and about 4 seconds per 384 px image on a laptop CPU: acceptable for a demo, free to
  host, private by construction, and it never sleeps. A server stays the right answer for
  large models, batch throughput, or devices too weak to run the model.
- **ONNX Runtime Web over TensorFlow.js or a hand-written WebGPU shader:** it runs the exact
  graph we already validated, so parity is checkable: on identical inputs the browser output
  matched Python ONNX Runtime to within 1/255 (colour preservation within 4/255, from
  Pillow's integer YCbCr rounding).
- **Single-threaded WASM over WebGPU (for now):** WASM works in every browser; WASM threads
  need cross-origin isolation headers that static hosting does not send, and WebGPU is not
  available everywhere yet. Both are the next speed-ups, with WASM as the fallback.
- **One shared sizing rule, tested across languages:** `tests/test_web.py` runs `fitSize`
  in Node and compares it with `fit_within`, so the browser and server feed the model the
  same shapes.
- **Torch-free serving image:** `requirements/serve.txt` is generated from `uv.lock` without
  PyTorch, keeping the container small; its environment was reproduced and exercised end to
  end (health, UI, examples, stylise) because Docker Hub was unreachable from the build
  sandbox.

### d) Interview questions

**Q1. "Hugging Face made your Docker deployment paid. How did you still ship, and what did you
trade off?"**
*Model answer:* I moved inference to the client. The model was already an ONNX graph for the
server, so I ran the same file with ONNX Runtime Web in a Web Worker and hosted the page as a
free static Space. The trade-offs: every visitor downloads 28 MB once (cached afterwards),
latency depends on their device (about 4 s at 384 px on a laptop, single-threaded), and I
lose central control such as rate limiting and monitoring. What I gain: zero hosting cost, no
cold starts, unlimited scale and privacy, because images never leave the device. I verified
parity against the Python runtime so the demo shows the model I evaluated.

**Q2. "How do you make sure the browser version produces the same result as the server?"**
*Model answer:* Separate the model from the preprocessing. The model is the identical ONNX
file, so I fed both runtimes the same pre-resized pixels and compared outputs: maximum
difference 1/255, which is rounding. The remaining risk is preprocessing, so the sizing rule
is a shared contract tested in both languages (Node runs `fitSize`, pytest compares it with
`fit_within`), and colour conversion uses the same BT.601 coefficients as Pillow. Resampling
differs (canvas versus Lanczos), which changes pixels slightly but not behaviour, and I would
document that rather than claim bit-exactness.

**Q3. "Your browser inference takes 4 seconds. How would you make it faster?"**
*Model answer:* In order of impact: run on the GPU with the WebGPU execution provider and fall
back to WASM; enable WASM multithreading by serving COOP/COEP headers (or a service worker
that adds them) so the convolutions use several cores; split the graph so the VGG encoder
features of the photo and painting are cached and moving the strength slider only reruns
AdaIN and the decoder; quantise the weights (fp16 or int8 with a quality check on the
held-out set) to cut both download size and compute; and default to a smaller output size
with an option to render the final image larger.

---

