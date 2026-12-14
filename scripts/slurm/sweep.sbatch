#!/bin/bash
#SBATCH --job-name=unimask-sweep
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=250G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/sweep-%A_%a.out
#SBATCH --error=logs/sweep-%A_%a.out
#
# Array sweep over (mask source x seed). One array task per run.
#
#   MASK_SOURCES="random unet mlp" SEEDS="0 1 2 3 4" \
#     sbatch --array=0-14%4 scripts/slurm/sweep.sbatch configs/pretrain/imagenet100.yaml
#
# The %N throttle matters: without it the array claims every free GPU on the
# partition at once. Size the array as (#sources * #seeds) - 1.
#
# The task index decomposes as index = source_index * n_seeds + seed_index, so
# every seed of one configuration is contiguous and a partially completed sweep
# still yields complete seed groups for the sources that finished.

# $0 inside an sbatch job is a copy in the slurm spool directory, so
# dirname "$0" does not point at the repository. SLURM_SUBMIT_DIR does.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

CONFIG="${1:?usage: sweep.sbatch <config>}"
shift || true

read -ra SOURCES <<< "${MASK_SOURCES:-random block grid mlp self_attn unet attmask_high attmask_hint hpm random_param_matched static_learned}"
read -ra SEED_LIST <<< "${SEEDS:-0 1 2 3 4}"

N_SEEDS=${#SEED_LIST[@]}
TASK="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"
TOTAL=$(( ${#SOURCES[@]} * N_SEEDS ))
if (( TASK >= TOTAL )); then
  echo "task ${TASK} is beyond the ${TOTAL} configured runs; nothing to do"
  exit 0
fi

MASK_SOURCE="${SOURCES[$(( TASK / N_SEEDS ))]}"
SEED="${SEED_LIST[$(( TASK % N_SEEDS ))]}"
echo "sweep task ${TASK}/${TOTAL}: source=${MASK_SOURCE} seed=${SEED}"

NGPU="${SLURM_GPUS_ON_NODE:-1}"
launch "${NGPU}" main.py pretrain --config "${CONFIG}" \
  --set "mask.source=${MASK_SOURCE}" --seed "${SEED}" "$@"
