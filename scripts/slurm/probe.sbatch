#!/bin/bash
#SBATCH --job-name=segpool-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Linear probe and k-NN on CIFAR-10, CIFAR-100 and Flowers-102 (2 to 4 minutes).
#   sbatch scripts/slurm/probe.sbatch <encoder.pt> <out_dir>
source scripts/slurm/common.sh
need_python EVAL_PYTHON
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
"${EVAL_PYTHON}" tools/evaluate.py probe --checkpoint "${1:?encoder}" --out-dir "${2:?out dir}"
