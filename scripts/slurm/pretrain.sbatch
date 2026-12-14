#!/bin/bash
#SBATCH --job-name=unimask-pt
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=250G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/pretrain-%j.out
#SBATCH --error=logs/pretrain-%j.out
#
#   sbatch scripts/slurm/pretrain.sbatch <config> <mask_source> <seed> [extra --set args]
#
# Example:
#   sbatch scripts/slurm/pretrain.sbatch configs/pretrain/imagenet100.yaml unet 0
#
# --requeue is deliberately NOT set: a preempted run resumes from last.pt via
# `--set train.resume=...`, which is explicit and leaves the partial run's logs
# intact, rather than silently restarting from epoch 0 and overwriting them.

# $0 inside an sbatch job is a copy in the slurm spool directory, so
# dirname "$0" does not point at the repository. SLURM_SUBMIT_DIR does.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

CONFIG="${1:?usage: pretrain.sbatch <config> <mask_source> <seed> [extra]}"
MASK_SOURCE="${2:?missing mask source}"
SEED="${3:-0}"
shift 3 || true

NGPU="${SLURM_GPUS_ON_NODE:-1}"
launch "${NGPU}" main.py pretrain --config "${CONFIG}" \
  --set "mask.source=${MASK_SOURCE}" --seed "${SEED}" "$@"
