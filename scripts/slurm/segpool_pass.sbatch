#!/bin/bash
#SBATCH --job-name=unimask-segpool-pass
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# One batch through SAM2 at the tuned settings (seconds per image) plus one
# ViT-B forward. Well under the limit; short so it backfills.
#SBATCH --time=00:30:00
#SBATCH --output=logs/segpool-pass-%j.out
#SBATCH --error=logs/segpool-pass-%j.out
#
# One segpool training forward, end to end, with the label maps drawn:
#
#   sbatch scripts/slurm/segpool_pass.sbatch                      # sam2, 8 images
#   sbatch scripts/slurm/segpool_pass.sbatch --shrinkage 0.5 --batch-size 4
#
# HF_HOME is pinned to the HOME cache for the same reason as sam_preview.sbatch:
# a compute node may have no outbound network, so a cache miss is a hang.

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_OFFLINE=1

export UNIMASK_ANALYSIS_DIR="runs/analysis/$(date +%Y%m%d-%H%M%S)_segpool_pass_${SLURM_JOB_ID:-local}"
mkdir -p "${UNIMASK_ANALYSIS_DIR}"
echo "output      ${UNIMASK_ANALYSIS_DIR}"

launch 1 scripts/segpool_pass.py "$@"
