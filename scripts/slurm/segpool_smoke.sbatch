#!/bin/bash
#SBATCH --job-name=unimask-segpool-smoke
#SBATCH --account=eng_viva
# The interactive partition has its own QOS (2 GPUs per user), separate from the
# gpu partition's 32-GPU cap -- which the segmentation precompute is filling.
#SBATCH --partition=interactive
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/segpool-smoke-%j.out
#SBATCH --error=logs/segpool-smoke-%j.out
#
# Does segpool train on the SAM2 cache? A short run, not an experiment: the images
# segmented so far, a few epochs, no evaluation.
#
#   sbatch scripts/slurm/segpool_smoke.sbatch                  # segpool, stl10
#   sbatch scripts/slurm/segpool_smoke.sbatch random stl10     # reference arm
#   EPOCHS=5 sbatch scripts/slurm/segpool_smoke.sbatch segpool imagenet1k
#
# Every arm reads through the cache, so every arm trains on the SAME images: the
# ones segmented so far. Only segpool uses the label maps.
#
# What to read in the log, per step and per epoch:
#   recon                       reconstruction loss -- should fall as in any MAE run
#   segpool_pair_agreement      how often f_theta orders two patches the way its
#                               target G does. 0.5 = chance. Rising = f_theta is
#                               learning to predict the segmentation-pooled loss.
#   segpool_target_defined      share of patches G is defined on (visible patches
#                               count when their region holds a masked patch)

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

MASK_SOURCE="${1:-segpool}"
DATASET="${2:-stl10}"
shift 2 || shift $# || true
EPOCHS="${EPOCHS:-10}"

export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_OFFLINE=1

# Scorer kwargs only for the sources that take them.
SOURCE_ARGS=()
case "${MASK_SOURCE}" in
  segpool) SOURCE_ARGS=(--set mask.kwargs.arch=unet --set mask.kwargs.segmenter=sam2) ;;
  hpm)     SOURCE_ARGS=(--set mask.kwargs.arch=unet) ;;
esac

launch 1 main.py pretrain --config configs/pretrain/stl10.yaml \
  --set "data.name=${DATASET}" \
  --set "mask.source=${MASK_SOURCE}" "${SOURCE_ARGS[@]}" \
  --set data.segmentation_cache=auto \
  --set data.batch_size=64 --set data.num_workers=8 \
  --set "train.epochs=${EPOCHS}" --set train.warmup_epochs=1 \
  --set train.log_every=20 --set train.checkpoint_every=0 \
  --set diagnostics.visualize_every=1 --set logging.wandb=false \
  --out-dir "runs/segpool_smoke/${MASK_SOURCE}_${DATASET}_${SLURM_JOB_ID:-local}" "$@"
