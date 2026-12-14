#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# torch 1.13.1+cu117 (hpm_orig env) has kernels up to Ampere.
#SBATCH --constraint=a100|a6000|a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=dynamics
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Training-dynamics stage 1 (scripts/analysis/dump_dynamics.py) for the original-HPM-code runs, then stage 2
# (scripts/analysis/dynamics_analysis.py, bound env). Submit from the repo root: sbatch scripts/slurm/dynamics.sbatch
set -euo pipefail
OUT=/scratch/$USER/unimask_runs/analysis
mkdir -p "$OUT" logs
/scratch/$USER/.conda/envs/hpm_orig/bin/python scripts/analysis/dump_dynamics.py --n 256 --out "$OUT/dynamics.npz"
~/.conda/envs/bound/bin/python scripts/analysis/dynamics_analysis.py --maps "$OUT/dynamics.npz"
