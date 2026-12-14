# Tables and figures

`results/` holds the evaluation outputs of the paper's 16 pre-training runs, so the tables rebuild without a GPU. Use the `segpool-eval` environment.

| Paper item | Command | Needs | Output |
|---|---|---|---|
| Tables I, II, III | `python scripts/tables/make_tables.py` | `results/stl10_epoch500/` (included) | `tables/{main,ablation,occlusion}.tex` |
| Fig. 1, predictor maps | `python scripts/figures/make_figures.py qualitative --analysis $SEGPOOL_RUNS/analysis` | [step 4](REPRODUCE.md#step-4-analysis); the maps contain STL-10 images and are not included | `figures/qualitative.pdf` |
| Fig. 2, method | `bash scripts/figures/pipeline/render.sh` | Node.js, LibreOffice, `pdftoppm`; panels included | `scripts/figures/pipeline/segpool_pipeline.pdf` |
| Fig. 3, training dynamics | `python scripts/figures/make_figures.py dynamics` | `results/analysis/dynamics_metrics.csv` (included) | `figures/dynamics_row.pdf` |
| README occlusion plot | `python scripts/figures/make_figures.py occlusion` | `results/stl10_epoch500/` (included) | `figures/occlusion.pdf` |

To build the tables from your own runs: `python scripts/tables/make_tables.py --results $SEGPOOL_RUNS`.

## Expected values

**Table I** is in the [README](../README.md#results).

**Table II**, top-1 accuracy (%). Occ.: CIFAR-100 probe with a block of 100 patches dropped.

| Method | Seeds | C10 | C100 | Flowers | Fine-tune | Occ. |
|---|---|---|---|---|---|---|
| MAE | 3 | 79.2 | 54.8 | 60.5 | 78.9 | 28.6 |
| + block mask | 1 | 79.2 | 52.4 | 57.1 | 78.0 | 38.9 |
| + random whole SAM 2 regions | 1 | 72.9 | 48.6 | 51.5 | 74.3 | 32.6 |
| HPM | 3 | 81.0 | 56.7 | 67.7 | 81.2 | 31.6 |
| SegPool, λ = 0.5 | 3 | 81.3 | 57.6 | 67.2 | 81.0 | 36.3 |
| SegPool, λ = 0 | 3 | 81.9 | 58.2 | 70.1 | 81.6 | 35.3 |
| SegPool, λ = 1 | 1 | 79.4 | 55.2 | 63.0 | 79.8 | 36.9 |
| SegPool, SLIC regions | 1 | 79.9 | 55.9 | 64.6 | 80.6 | 35.1 |

**Table III**, linear probe (%) with random patches dropped, 3 seeds.

| Method | C100 0% | 25% | 50% | 75% | Flowers 0% | 25% | 50% | 75% |
|---|---|---|---|---|---|---|---|---|
| MAE | 58.3 | 55.8 | 48.3 | 31.2 | 61.6 | 60.3 | 55.9 | 42.3 |
| HPM | 61.0 | 59.1 | 52.8 | 37.4 | 69.4 | 68.0 | 64.6 | 53.3 |
| SegPool, λ = 0.5 | 60.4 | 59.4 | 56.0 | 45.2 | 68.8 | 67.9 | 66.0 | 59.6 |

## Numbers in the text

| Number | Source (included) | Script |
|---|---|---|
| Largest masked-patch loss ≈ 27 × the median (HPM, epoch 500) | `results/analysis/patch_loss_tail.json`, `hpm_e500_own`, middle value of `per_image_max_over_median` | `scripts/analysis/patch_loss_tail.py` |
| Agreement with Grad-CAM, 0.27 vs. 0.16; +0.04 with center bias removed | `results/analysis/saliency_summary.md` | `scripts/analysis/saliency_compare.py` |
| Loss on smooth patches, region share of the loss, object share of hard picks | `results/analysis/dynamics_summary.md` | `scripts/analysis/dynamics_analysis.py` |

Epochs in these files are 0-indexed: 499 is the paper's epoch 500.
