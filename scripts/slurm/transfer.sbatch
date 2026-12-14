#!/bin/bash
#SBATCH --job-name=segpool-transfer
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Low-shot probes and occlusion robustness on CIFAR-100 and Flowers-102 (8 to 11 minutes).
#   sbatch scripts/slurm/transfer.sbatch <encoder.pt> <out_dir>
source scripts/slurm/common.sh
need_python EVAL_PYTHON
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
"${EVAL_PYTHON}" tools/transfer_suite.py --checkpoint "${1:?encoder}" --out-dir "${2:?out dir}" --workers 8 \
  --datasets cifar100,flowers102 --lowshot --occlusion --occlusion-mode both
