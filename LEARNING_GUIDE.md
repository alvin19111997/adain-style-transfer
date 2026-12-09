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
