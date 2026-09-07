#!/bin/bash
#SBATCH --job-name=unimask-smoke
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke-%j.out
#SBATCH --error=logs/smoke-%j.out
#
# End-to-end smoke test: 1 GPU, 256 images, 2 epochs.
# Confirms the loop runs, the mask budget holds, diagnostics accumulate, and
# logging writes. Not a scientific configuration.
#
#   sbatch scripts/slurm/smoke.sbatch [mask_source]

# $0 inside an sbatch job is a copy in the slurm spool directory, so
# dirname "$0" does not point at the repository. SLURM_SUBMIT_DIR does.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

MASK_SOURCE="${1:-random}"
launch 1 main.py pretrain --config configs/smoke.yaml \
  --set "mask.source=${MASK_SOURCE}" \
  --out-dir "runs/smoke/${MASK_SOURCE}"
