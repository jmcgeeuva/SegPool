#!/bin/bash
#SBATCH --job-name=segpool-regions
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# SAM 2 region maps of the STL-10 unlabeled images, one worker per GPU (about 180 GPU-hours).
# Finished chunks are kept: if the time limit ends the job, submit it again.
#
#   sbatch scripts/slurm/precompute_regions.sbatch
#   sbatch scripts/slurm/precompute_regions.sbatch --backbone slic --slic-region-patches 30
source scripts/slurm/common.sh
need_python EVAL_PYTHON
regions() { "${EVAL_PYTHON}" tools/precompute_regions.py "$@"; }

regions --prepare "$@" || exit 1             # meta.json has a single writer
IFS=, read -ra DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0}"
for w in "${!DEVICES[@]}"; do
  CUDA_VISIBLE_DEVICES="${DEVICES[$w]}" regions --worker "${w}" --num-workers "${#DEVICES[@]}" "$@" &
done
wait
regions --verify --verify-sample 2000 "$@"
