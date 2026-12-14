#!/bin/bash
#SBATCH --job-name=unimask-sam
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Short on purpose: SAM's automatic mask generator over a handful of images is
# seconds on a GPU. A 20-minute limit also backfills ahead of the multi-hour
# pretraining jobs sitting in the queue.
#SBATCH --time=00:20:00
#SBATCH --output=logs/sam-%j.out
#SBATCH --error=logs/sam-%j.out
#
#   sbatch scripts/slurm/sam_preview.sbatch [extra args for sam_preview.py]
#
# Runs BOTH figures in one allocation, because the queue wait dominates the
# compute and the two differ only in what they draw over the same masks.
#
# HF_HOME is pinned to the HOME cache rather than /scratch: /scratch may be
# node-local, and a compute node here may have no outbound network, so a cache
# miss is a hang rather than a download. The weights are staged there already.

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_OFFLINE=1

# One directory for this JOB, not one per invocation. The two modes below are
# separate python processes and would otherwise timestamp themselves minutes
# apart, splitting a single job's figures across two folders.
# Name the folder for what actually ran. Pinning it here is what keeps the two
# modes together, but it also means the script's own slug is bypassed, so the
# backbone and dataset have to be recovered from the arguments.
BACKBONE=sam; DATASET=stl10
prev=""
for a in "$@"; do
  case "${prev}" in --backbone) BACKBONE="$a" ;; --dataset) DATASET="$a" ;; esac
  case "$a" in --backbone=*) BACKBONE="${a#*=}" ;; --dataset=*) DATASET="${a#*=}" ;; esac
  prev="$a"
done
export UNIMASK_ANALYSIS_DIR="runs/analysis/$(date +%Y%m%d-%H%M%S)_${BACKBONE}_${DATASET}_${SLURM_JOB_ID:-local}"
mkdir -p "${UNIMASK_ANALYSIS_DIR}"
echo "output      ${UNIMASK_ANALYSIS_DIR}"

echo "== plain preview: segments vs the patch grid"
launch 1 scripts/segmentation/sam_preview.py "$@"

echo
echo "== pooling: synthetic Gaussian loss profile, averaged per segment"
launch 1 scripts/segmentation/sam_preview.py --with-loss-profile "$@"
