# Full training run on Kaggle

`notebooks/kaggle_train.ipynb` runs Step 4 end to end on a free Kaggle GPU: decoder training on
MS-COCO + WikiArt, the alpha / style_weight ablation on held-out images, loss curves and an
alpha grid. Nothing is downloaded to your own machine except the ~15 MB results archive.

## One-time setup

1. **GitHub token.** The repository is private, so the notebook needs read access.
   GitHub → Settings → Developer settings → Fine-grained tokens → Generate new token:
   - Repository access: *Only select repositories* → `adain-style-transfer`
   - Permissions: *Contents: Read-only*. Nothing else.
   - Expiration: 7 days is enough.
   Never paste the token into a notebook cell, a chat or a commit.
2. **Kaggle account** with phone verification (required for GPU and Internet access).

## Run

1. Kaggle → Create → New Notebook → File → Import Notebook → upload
   `notebooks/kaggle_train.ipynb`.
2. Right-hand panel, *Session options*: Accelerator **GPU T4 x2** (or P100), Internet **On**.
3. *Add Input*: search for and add
   - a COCO 2017 dataset that contains `train2017/` and `val2017/` image folders, and
   - a WikiArt dataset (any version with image files in sub-folders).
4. *Add-ons → Secrets*: add `GITHUB_TOKEN` with the token above, and tick it for this notebook.
5. Run cells 1–2. Cell 2 prints the input folders; if they differ from the paths in cell 3,
   edit `CONTENT_DIR`, `EVAL_CONTENT_DIR` and `STYLE_DIR`.
6. *Save Version → Save & Run All (Commit)*. A committed run keeps going with the browser closed
   and keeps `/kaggle/working` as the version's output.

Expected time on a T4 with fp16 + GradScaler: roughly 2–3 hours for 40k training iterations
and about 1 hour for the four 5k-iteration ablation runs, well inside Kaggle's 12-hour limit.
If a session is cut off, run it again: `adain-train --resume` continues from the latest
checkpoint.

## Bring the results back

From the version's *Output* tab download `adain_results.zip`, then on your PC:

```powershell
Expand-Archive "$env:USERPROFILE\Downloads\adain_results.zip" -DestinationPath .
```

This places `checkpoints/decoder_final.pth`, `checkpoints/metrics.jsonl` and `artifacts/`
(loss curves, alpha grid, `ablation/ablation.csv` and `ablation.md`) in the repository.
Weights stay out of git (`.gitignore`); the ablation table and images go into the learning guide
and README.

Afterwards, delete the GitHub token (or let it expire) and remove the Kaggle secret.
