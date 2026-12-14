#!/bin/bash
#SBATCH --job-name=segpool-convert
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#
# Extract the encoder of a finished run (CPU, about 1 minute).
#   sbatch scripts/slurm/convert.sbatch <run> [0-indexed epoch, default 499]
source scripts/slurm/common.sh
need_python EVAL_PYTHON
RUN="${SEGPOOL_RUNS}/pretrain/${1:?usage: convert.sbatch <run> [epoch]}"; E="$(printf '%04d' "${2:-499}")"
CKPT=( "${RUN}"/mae_vit_*_"${E}".pth )
[[ ${#CKPT[@]} == 1 && -f "${CKPT[0]}" ]] || { echo "no epoch-${E} checkpoint in ${RUN}; has the run finished?"; exit 1; }
"${EVAL_PYTHON}" tools/convert_checkpoint.py "${CKPT[0]}" "${RUN}/encoder_${E}.pt"
