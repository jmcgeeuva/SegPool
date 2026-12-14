#!/bin/bash
#SBATCH --job-name=unimask-decompose
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/decompose-%j.out
#SBATCH --error=logs/decompose-%j.out
#
# Offline decomposition of per-patch reconstruction loss into a stationary
# (aleatoric) and a time-varying (epistemic) component. Trains nothing: a few
# forward passes per checkpoint. Minutes, not hours.
#
#   sbatch scripts/slurm/decompose.sbatch                       # random arm, defaults
#   sbatch scripts/slurm/decompose.sbatch runs/stl10_prelim/hpm/stl10/seed0
#   sbatch scripts/slurm/decompose.sbatch <run_dir> --num-images 512 --mask-draws 5

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

RUN_DIR="${1:-runs/stl10_prelim/random/stl10/seed0}"
shift || true

# The script picks its own timestamped directory under runs/analysis/ and drops
# a meta.json beside the result, so repeated runs accumulate instead of
# overwriting each other. Pinned here only to get the job id into the name.
export UNIMASK_ANALYSIS_DIR="runs/analysis/$(date +%Y%m%d-%H%M%S)_decompose_${SLURM_JOB_ID:-local}"
mkdir -p "${UNIMASK_ANALYSIS_DIR}"
echo "output      ${UNIMASK_ANALYSIS_DIR}"

launch 1 scripts/analysis/decompose_patch_loss.py --run-dir "${RUN_DIR}" "$@"
