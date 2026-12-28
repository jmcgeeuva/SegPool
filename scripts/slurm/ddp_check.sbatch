#!/bin/bash
#SBATCH --job-name=unimask-ddp
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH --output=logs/ddp-%j.out
#SBATCH --error=logs/ddp-%j.out
#
# Exercise the distributed path before committing GPU-hours to it. Checks that
# torchrun launches, the sampler shards, the diagnostics all-reduce across ranks,
# only rank 0 writes, and DDP does not need find_unused_parameters.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
# Pick the environment for the GPU this job landed on (bound, or bound-blackwell
# on Blackwell), then let common.sh use the same one.
source "${REPO_ROOT}/scripts/pick-env.sh" bound bound-blackwell
export CONDA_ENV="${CONDA_DEFAULT_ENV:-bound}"
source "${REPO_ROOT}/scripts/slurm/common.sh"
export TORCH_DISTRIBUTED_DEBUG=DETAIL

launch 2 main.py pretrain --config configs/smoke.yaml \
  --set mask.source="${1:-unet}" --set data.subset=512 --set train.epochs=2 \
  --out-dir "runs/ddp_check/${TAG:-${1:-unet}}"
