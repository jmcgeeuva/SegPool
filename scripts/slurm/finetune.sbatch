#!/bin/bash
#SBATCH --job-name=segpool-finetune
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Full fine-tuning for 50 epochs (about 45 minutes).
#   sbatch scripts/slurm/finetune.sbatch <encoder.pt> <out_dir> [dataset, default cifar100]
source scripts/slurm/common.sh
need_python EVAL_PYTHON
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
"${EVAL_PYTHON}" tools/evaluate.py finetune --checkpoint "${1:?encoder}" --out-dir "${2:?out dir}" \
  --dataset "${3:-cifar100}"
