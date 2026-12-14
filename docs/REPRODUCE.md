# Reproducing the experiments

## Setup

Run everything from the repository root. Put your settings in `paths.local.sh` (ignored by git); `paths.sh` and every job read it:

```bash
export SEGPOOL_DATA=/data/segpool/datasets SEGPOOL_REGIONS=/data/segpool/regions SEGPOOL_RUNS=/data/segpool/runs
export SBATCH_ACCOUNT=my-allocation SBATCH_PARTITION=gpu   # read by sbatch itself
export SBATCH_CONSTRAINT='a100|a6000|a40'                  # GPU types that PyTorch 1.13 supports
```

The jobs find the two conda environments by name; set `PRETRAIN_PYTHON` and `EVAL_PYTHON` to use others. Logs go to `logs/`.

**Without Slurm**, run the same files with `bash` instead of `sbatch` (`ARM=hpm bash scripts/slurm/pretrain.sbatch`). Each one sets its paths and runs one plain Python command. The exceptions are `pretrain.sh` and `evaluate_run.sh`, which only submit jobs.

## Overview

| Step | Produces | Job | Needs | Hardware | Time |
|---|---|---|---|---|---|
| 1. Region maps | SAM 2 cache | `precompute_regions.sbatch` | [datasets](DATASETS.md) | 4 GPUs | about 180 GPU-hours |
| 2. Pre-training | 16 encoders | `pretrain.sh` | step 1 (SegPool, region control) | 1 GPU, 12 CPUs, 64 GB | see below |
| 3. Evaluation | Tables I–III | `evaluate_run.sh` | step 2 | 1 GPU, 10 CPUs, 96 GB | about 1 h per encoder |
| 4. Analysis | Figs. 1 and 3, in-text numbers | `analysis.sbatch` | seed-0 MAE, HPM, SegPool | 1 GPU, 8 CPUs, 48 GB | dynamics: 3 min; loss tail: 2 min; rest not recorded |

Times are from our Slurm records on A100, A6000 and A40 GPUs.

## Step 2: pre-training

The recipe is HPM's ViT-B/16 recipe with the data and epoch count changed: 500 epochs, 224 px, 75% masking, effective batch 256 (64 × 4 accumulation steps), base learning rate 1.5e-4, 40 warm-up epochs. Each command submits a chain of 12-hour jobs that resume one another and prints the last job id.

| Run | Seeds | Command (`bash scripts/slurm/pretrain.sh`) | GPU-hours per run |
|---|---|---|---|
| MAE | 0, 1, 2 | `ARM=mae SEED=0` | 25–32 |
| HPM | 0, 1, 2 | `ARM=hpm SEED=0` | 51–61 |
| SegPool, λ = 0.5 | 0, 1, 2 | `ARM=segpool SEED=0` | 69 |
| SegPool, λ = 0 | 0, 1, 2 | `ARM=segpool LAMBDA=0 SUFFIX=_lam0 SEED=0` | 60–72 |
| SegPool, λ = 1 | 0 | `ARM=segpool LAMBDA=1 SUFFIX=_lam1` | 72 |
| SegPool, SLIC | 0 | `ARM=segpool SUFFIX=_slic REGIONS=$SEGPOOL_REGIONS/stl10/pretrain_slic_224` | 50 |
| Block mask | 0 | `ARM=block` | 17 |
| Random SAM 2 regions | 0 | `ARM=segment_random` | 34 |

Put the variables in front of the command, for example:

```bash
ARM=segpool LAMBDA=0 SUFFIX=_lam0 SEED=1 bash scripts/slurm/pretrain.sh
```

Hours depend on the GPU type each job received, so they do not rank the methods by speed. A finished run has `..._0499.pth` in `$SEGPOOL_RUNS/pretrain/<run>/`, where `<run>` is for example `segpool500_lam0_stl10_s1`.

## Step 3: evaluation

```bash
bash scripts/slurm/evaluate_run.sh segpool500_lam0_stl10_s1 [job id to wait for]
```

This converts the checkpoint (1 to 2 minutes, CPU) and then submits three jobs:

| Job | Command it runs | Time | Output under `$SEGPOOL_RUNS` |
|---|---|---|---|
| `probe.sbatch` | `tools/evaluate.py probe` | 2–4 min | `probe/<run>/summary.json` |
| `transfer.sbatch` | `tools/transfer_suite.py --datasets cifar100,flowers102 --lowshot --occlusion --occlusion-mode both` | 8–11 min | `transfer/<run>/transfer_suite.json` |
| `finetune.sbatch` | `tools/evaluate.py finetune --dataset cifar100` | 43–44 min | `finetune/<run>_cifar100/summary.json` |

Each job takes `<encoder.pt> <out_dir>` and can be submitted alone. Evaluation uses seed 0 throughout and the settings in `configs/stl10_eval.json`.

- The paper reports accuracy after the last epoch (`top1`), not `best_top1`, which is selected on the test set.
- `probe` augments the training images; `transfer` uses center crops. Their clean accuracies therefore differ (Table I vs. the 0% column of Table III).

The spread over pre-training seeds is the ± in the tables, 0.1 to 2.4 points on clean metrics. Expect differences of that size when you retrain.

## Step 4: analysis

```bash
sbatch scripts/slurm/analysis.sbatch
```

It runs six scripts on the seed-0 encoders of MAE, HPM and SegPool (λ = 0.5) and writes to `$SEGPOOL_RUNS/analysis/`. It downloads a ResNet-50 and DINOv2 with registers; on nodes without internet access, download them first (torchvision and Hugging Face caches).

## Baselines

MAE and HPM run from the same files as SegPool. This repository is a fork of [HPM](https://github.com/Haochen-Wang409/HPM) at commit `c15ae90`; see every change to HPM's files with

```bash
git diff c15ae90 -- main_pretrain.py engine_pretrain.py
```

- **Added** (marked `[segpool]`, `[control]`): the options `--segpool_shrinkage` (λ), `--seg_cache`, `--seg_dataset` and `--mask_source`. Without them the code path is HPM's.
- **Fixed** (marked `[fix]`): `--no_learning_loss`, since plain MAE could not be selected from the command line; a crash on the undefined `--byol` option; resuming without an EMA teacher; and resuming, which skipped one epoch each time.

HPM's ImageNet evaluation and fine-tuning scripts are not used by the paper and are not included; use the original repository for those.

The block and random-region controls replace MAE's random mask and hide exactly 147 of 196 patches, as all methods do. Unlike BEiT's original block masking, the excess patches are dropped at random to keep that budget exact.
