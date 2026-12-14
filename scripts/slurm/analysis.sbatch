#!/bin/bash
#SBATCH --job-name=segpool-analysis
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#
# The data of the qualitative and training-dynamics figures and the in-text predictor numbers.
# Needs the seed-0 runs of mae, hpm and segpool.    sbatch scripts/slurm/analysis.sbatch
source scripts/slurm/common.sh
need_python PRETRAIN_PYTHON
need_python EVAL_PYTHON
set -e
OUT="${SEGPOOL_RUNS}/analysis"; mkdir -p "${OUT}"
"${PRETRAIN_PYTHON}" scripts/analysis/dump_predictor_maps.py --out "${OUT}/predictor_maps_e499.npz"
"${PRETRAIN_PYTHON}" scripts/analysis/dump_dynamics.py       --out "${OUT}/dynamics.npz"
"${PRETRAIN_PYTHON}" scripts/analysis/patch_loss_tail.py     --out "${OUT}/patch_loss_tail.json"
"${EVAL_PYTHON}" scripts/analysis/saliency_compare.py  --maps "${OUT}/predictor_maps_e499.npz" --dino dinov2
"${EVAL_PYTHON}" scripts/analysis/dynamics_analysis.py --maps "${OUT}/dynamics.npz"
"${EVAL_PYTHON}" scripts/figures/make_figures.py dynamics qualitative --analysis "${OUT}"
