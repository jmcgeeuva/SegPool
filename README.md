# SegPool: Beyond Random, Learned Image Masking Policies

**Asilomar Conference on Signals, Systems, and Computers, 2026** · [BibTeX](#citation)

Jonathan McGee, Scott T. Acton
Department of Electrical and Computer Engineering, University of Virginia

<p align="center"><img src="assets/pipeline.jpg" width="95%" alt="SegPool inside HPM's training loop: the per-patch loss is pooled over SAM 2 regions and trains the mask predictor"></p>

Masked autoencoders learn by reconstructing hidden patches, so the choice of which patches to hide shapes what they learn. Hard Patches Mining (HPM) trains a predictor to hide the patches that are hardest to reconstruct, but it judges one patch at a time, a signal dominated by texture. **SegPool** trains the same predictor on the reconstruction loss pooled over SAM 2 regions, so it learns to rank objects instead of textures.

## Highlights

- **One change to HPM.** Only the predictor's training target is new. The model, mask, curriculum and recipe are HPM's, and all methods run in HPM's official code.
- **Better frozen features.** With λ = 0, SegPool beats HPM on every clean metric we report, e.g. CIFAR-100 linear probe 58.2 vs. 56.7 and k-NN 38.9 vs. 35.4 (3 pre-training seeds).
- **More robust to occlusion.** With 75% of the patches removed at test time, SegPool (λ = 0.5) leads HPM by 7.8 points on CIFAR-100 and 6.3 on Flowers-102.
- **Regions are used only in pre-training.** They are computed once, offline; the trained encoder is a plain ViT-B/16.

<p align="center"><img src="assets/qualitative.png" width="70%" alt="HPM's predictor scores look like speckled texture; SegPool's cover the object"></p>

## News

- **December 2026** Code released.

## Installation

Two conda environments are needed, because HPM's training code requires PyTorch 1.13 and `timm` 0.3.2.

```bash
git clone https://github.com/jmcgeeuva/SegPool.git
cd SegPool
conda env create -f environments/eval.yml          # SAM 2, evaluation, tables
conda env create -f environments/pretrain.yml      # pre-training
bash environments/patch_timm.sh segpool-pretrain   # timm 0.3.2 fix from HPM's README
```

Versions: Python 3.12, PyTorch 2.5.1, CUDA 12.4 (evaluation); Python 3.9, PyTorch 1.13.1, CUDA 11.7 (pre-training). The experiments ran on NVIDIA A100, A6000 and A40 GPUs. PyTorch 1.13 does not support newer GPU generations such as Blackwell.

## Quick start

Rebuild the paper's three tables from the result files in this repository (no GPU or dataset, a few seconds):

```bash
conda activate segpool-eval
python scripts/tables/make_tables.py               # writes tables/{main,ablation,occlusion}.tex
python -m unittest discover -s tests -t .          # 10 tests of the target, masks and region cache
```

The method itself is one function, [`segpool/target.py`](segpool/target.py). For patch *i* with reconstruction loss ℓ<sub>i</sub>, and G<sub>i</sub> the mean loss over the masked pixels of its region:

```
T_i = λ·G_i + (1 − λ)·ℓ_i    if patch i is masked
T_i = G_i                    if patch i is visible
```

## Datasets

| Dataset | Used for | Download |
|---|---|---|
| [STL-10](https://cs.stanford.edu/~acoates/stl10/) (100k unlabeled images) | pre-training | automatic |
| [CIFAR-10/100](https://www.cs.toronto.edu/~kriz/cifar.html) | probe, k-NN, low-shot, occlusion, fine-tuning | automatic |
| [Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | probe, k-NN, occlusion | automatic |

```bash
source paths.sh                                    # default folders; see the comments in the file
python tools/download_datasets.py stl10 cifar10 cifar100 flowers102
python tools/export_stl10_png.py                   # STL-10 as an image folder for HPM's loader
```

SegPool also needs the SAM 2 region maps (about 180 GPU-hours, 9.4 GB). See [docs/DATASETS.md](docs/DATASETS.md).

## Training

```bash
ARM=segpool bash scripts/slurm/pretrain.sbatch                          # SegPool, λ = 0.5, seed 0
ARM=segpool LAMBDA=0 SUFFIX=_lam0 bash scripts/slurm/pretrain.sbatch    # SegPool, λ = 0
ARM=hpm bash scripts/slurm/pretrain.sbatch                              # HPM
ARM=mae bash scripts/slurm/pretrain.sbatch                              # MAE
```

Each command pre-trains a ViT-B/16 for 500 epochs on one GPU and resumes if restarted. SegPool took 60–72 hours per run. Checkpoints go to `runs/pretrain/<run>/`. On a Slurm cluster, `bash scripts/slurm/pretrain.sh` submits the same run as a chain of 12-hour jobs.

## Testing

```bash
RUN=runs/pretrain/segpool500_lam0_stl10_s0
python tools/convert_checkpoint.py $RUN/mae_vit_base_patch16_dec512d8b_segpool_stl10_ep500_0499.pth $RUN/encoder_0499.pt
python tools/evaluate.py probe --checkpoint $RUN/encoder_0499.pt --out-dir runs/probe/segpool500_lam0_stl10_s0
```

This takes about 3 minutes on one GPU and writes the linear-probe and k-NN accuracies to `summary.json`. For this run (seed 0) the paper's values are in [`results/stl10_epoch500/probe/segpool500_lam0_stl10_s0/summary.json`](results/stl10_epoch500/probe/segpool500_lam0_stl10_s0/summary.json). Low-shot, occlusion and fine-tuning commands are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Results

ViT-B/16, 500 epochs on STL-10, mean ± s.d. over three pre-training seeds (top-1 accuracy, %).

| Method | Probe C10 | Probe C100 | Probe Flowers | k-NN C10 | k-NN C100 | k-NN Flowers | 10-shot C100 | Fine-tune C100 |
|---|---|---|---|---|---|---|---|---|
| MAE | 79.2 ± 0.9 | 54.8 ± 0.6 | 60.5 ± 0.5 | 61.7 ± 0.9 | 31.1 ± 1.3 | 37.3 ± 1.0 | 26.4 ± 0.7 | 78.9 ± 0.5 |
| HPM | 81.0 ± 0.5 | 56.7 ± 0.7 | 67.7 ± 1.6 | 65.5 ± 0.5 | 35.4 ± 0.7 | 47.1 ± 2.4 | 28.3 ± 0.2 | 81.2 ± 0.3 |
| SegPool, λ = 0.5 | 81.3 ± 0.1 | 57.6 ± 0.6 | 67.2 ± 0.2 | 67.8 ± 1.0 | 38.0 ± 1.0 | 45.6 ± 1.5 | 28.4 ± 0.4 | 81.0 ± 0.3 |
| **SegPool, λ = 0** | **81.9** ± 0.7 | **58.2** ± 0.6 | **70.1** ± 0.4 | **68.2** ± 0.4 | **38.9** ± 0.5 | **48.0** ± 2.2 | **29.0** ± 0.5 | **81.6** ± 0.3 |

λ = 0 is best on clean images; λ = 0.5 is slightly more robust to occlusion.

<p align="center"><img src="assets/occlusion.png" width="60%" alt="Linear probe accuracy as more of the image is hidden, for MAE, HPM and SegPool"></p>

Pre-trained checkpoints are not available for download yet.

## Baselines

All methods are pre-trained in this repository, in HPM's official code and with HPM's recipe; only the mask policy differs.

| Method | What it is | Code | Used as |
|---|---|---|---|
| [MAE](https://arxiv.org/abs/2111.06377) (CVPR 2022) | random masking | [Haochen-Wang409/HPM](https://github.com/Haochen-Wang409/HPM) @ `c15ae90` | HPM's code with the predictor switched off |
| [HPM](https://arxiv.org/abs/2304.05919) (CVPR 2023) | predictor trained on the per-patch loss; the method we modify | [Haochen-Wang409/HPM](https://github.com/Haochen-Wang409/HPM) @ `c15ae90` | Official code |
| Block mask | random rectangles, after [BEiT](https://arxiv.org/abs/2106.08254), with an exact patch budget | [`segpool/controls.py`](segpool/controls.py) | Our implementation |
| Random SAM 2 regions | whole regions in random order | [`segpool/controls.py`](segpool/controls.py) | Our control |
| SLIC regions | SegPool with superpixels instead of SAM 2 | [`segpool/regions.py`](segpool/regions.py) | Our ablation, using OpenCV's SLICO |

Our edits to HPM's files are listed in [docs/REPRODUCE.md](docs/REPRODUCE.md#baselines).

## Reproducing the paper

| I want to... | Go to |
|---|---|
| Prepare the datasets and region maps | [docs/DATASETS.md](docs/DATASETS.md) |
| Run the exact experiments, with Slurm or a plain shell | [docs/REPRODUCE.md](docs/REPRODUCE.md) |
| Rebuild the tables and figures | [docs/TABLES.md](docs/TABLES.md) |

## Citation

If this code or paper helps your research, please cite:

```bibtex
@inproceedings{mcgee2026segpool,
  author    = {McGee, Jonathan and Acton, Scott T.},
  title     = {Beyond Random: Learned Image Masking Policies},
  booktitle = {Proc. Asilomar Conf. Signals, Systems, and Computers},
  year      = {2026}
}
```

## Acknowledgments

This repository is a fork of [HPM](https://github.com/Haochen-Wang409/HPM), which builds on [MAE](https://github.com/facebookresearch/mae). Region maps come from [SAM 2](https://github.com/facebookresearch/sam2) through [Ultralytics](https://github.com/ultralytics/ultralytics). We thank the authors for releasing their code.

## License

Our code (`segpool/`, `evaluation/`, `tools/`, `scripts/`, `tests/`) is released under the [MIT License](LICENSE). The files taken from HPM (`main_pretrain.py`, `engine_pretrain.py`, `mask_transform.py`, `models_*.py`, `util/`) keep HPM's [Apache License 2.0](LICENSE.HPM); several of them derive from MAE, whose repository is licensed CC BY-NC 4.0. Ultralytics is an AGPL-3.0 dependency and is not included. Datasets and SAM 2 weights have their own terms.
