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
   - a COCO 2017 dataset that contains `test2017/` and `val2017/` image folders, and
   - a WikiArt dataset (any version with image files in sub-folders).
4. *Add-ons → Secrets*: add `GITHUB_TOKEN` with the token above, and tick it for this notebook.
5. Run cells 1–2. Cell 2 prints the input folders; if they differ from the paths in cell 3,
   edit `CONTENT_DIR`, `EVAL_CONTENT_DIR` and `STYLE_DIR`.
6. *Save Version → Save & Run All (Commit)*. A committed run keeps going with the browser closed
   and keeps `/kaggle/working` as the version's output.

The notebook trains on a seeded sample of 10,167 COCO images and 8,476 WikiArt paintings at
batch size 4 (the settings of the reference course). Eight WikiArt paintings that are excluded
from the training sample, plus COCO `val2017`, form the held-out evaluation set, and
`adain-ablate` warns if any evaluation image is also a training image.

Measured on a T4 (Version 2, 2026-12-10): about 1.57 it/s, so 21,190 training iterations take
3.8 hours and the four 2,000-iteration ablation runs 1.4 hours, 5.2 hours in total, inside
Kaggle's 12-hour limit. If a session is cut off, run it again: `adain-train --resume` continues
from the latest checkpoint.

## Reuse a trained decoder

To redo only the ablation and the alpha grid, open the notebook, *Add Input → Your Work →
Notebooks*, add the earlier version's output, and run *Save & Run All* again. The split cell
finds the earlier `checkpoints/` folder, copies it to `/kaggle/working/checkpoints`, and
`adain-train --resume` then sees training as complete (about 1.5 hours of GPU time instead
of 5).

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
