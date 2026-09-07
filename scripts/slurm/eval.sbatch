#!/bin/bash
#SBATCH --job-name=unimask-eval
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/eval-%j.out
#SBATCH --error=logs/eval-%j.out
#
#   sbatch scripts/slurm/eval.sbatch <config> <checkpoint> <out_dir> [extra --set]
#
# Single GPU: linear probe and kNN run on cached features, so the cost is one
# forward pass per split and the probe itself is a linear layer on CPU-sized
# tensors. Sharding that across GPUs would cost more in coordination than it saves.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

CONFIG="${1:?usage: eval.sbatch <config> <checkpoint> <out_dir> [extra]}"
CKPT="${2:?missing checkpoint}"
OUT="${3:?missing out dir}"
shift 3 || true

launch 1 main.py eval --config "${CONFIG}" --checkpoint "${CKPT}" --out-dir "${OUT}" "$@"
