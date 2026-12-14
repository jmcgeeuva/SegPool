#!/bin/bash
#SBATCH --job-name=unimask-eval
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Pin to architectures this torch build has kernels for. torch 2.5.1+cu124
# has no SASS for Blackwell (b200 sm_100, rtx_pro_6000 sm_120) and dies with
# "no kernel image is available for execution on the device" -- after the job
# has already been scheduled and the data loaded.
#SBATCH --constraint=a100|a6000|a40|v100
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
