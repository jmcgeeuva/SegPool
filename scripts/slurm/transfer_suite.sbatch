#!/bin/bash
#SBATCH --job-name=unimask-transfer
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/transfer-%j.out
#SBATCH --error=logs/transfer-%j.out
#
# Frozen-feature transfer suite (full / low-shot / occlusion), one checkpoint:
#   sbatch scripts/slurm/transfer_suite.sbatch <config> <checkpoint> <out_dir> \
#       --datasets cifar100,flowers102 --lowshot --occlusion
# See scripts/evaluation/transfer_suite.py. Features are cached in <out_dir>/features, so a
# resubmission after a timeout resumes rather than re-extracting.

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

CONFIG="${1:?usage: transfer_suite.sbatch <config> <checkpoint> <out_dir> [args]}"
CKPT="${2:?missing checkpoint}"
OUT="${3:?missing out dir}"
shift 3 || true
launch 1 scripts/evaluation/transfer_suite.py --config "${CONFIG}" --checkpoint "${CKPT}" \
    --out-dir "${OUT}" --workers 8 "$@"
