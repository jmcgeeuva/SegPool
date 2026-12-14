#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# torch 1.13.1+cu117 has kernels up to Ampere; a6000/a40/a100 are all sm_80/86.
#SBATCH --constraint=a100|a6000|a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Pretraining with the ORIGINAL HPM code (baselines/hpm @ c15ae90), not our port,
# in its own env (/scratch/$USER/.conda/envs/hpm_orig: torch 1.13.1, timm 0.3.2).
# Their code is unchanged except fixes for three startup/resume bugs and a
# --no_learning_loss switch (plain MAE was unreachable from the CLI), see
# /scratch/$USER/unimask_runs/external/hpm_runtime_fixes.patch.
#
# RUN IT WITH bash, NOT sbatch -- it submits a chain of LINKS singleton jobs.
# Each resumes from their <model>_<experiment>_temp.pth (written every epoch).
#
#   ARM=hpm bash scripts/slurm/hpm_orig_pretrain.sbatch    # --learning_loss --relative
#   ARM=mae bash scripts/slurm/hpm_orig_pretrain.sbatch    # --no_learning_loss: their plain MAE
#   ARM=block bash ...           # MAE + BEiT-style block mask (shape control)
#   ARM=segment_random bash ...  # MAE + random whole SAM 2 regions (shape control)
#   ARM=segpool SEG_CACHE=<dir> SUFFIX=_slic bash ...  # segpool on another region cache
#   ARM=segpool bash scripts/slurm/hpm_orig_pretrain.sbatch  # HPM, predictor target pooled over
#                                     SAM2 segments (baselines/hpm/segpool_hpm.py); SHRINKAGE=0.5
#
# Recipe = their scripts/pretrain_base.sh (blr 1.5e-4, wd 0.05, warmup 40, decoder
# 512d8b, no norm_pix_loss, effective batch 256) with only data and epochs
# changed. Effective batch 256 = 64 per step x 4 accumulation on one GPU.
# Data: STL-10 unlabeled 100k exported to PNG, as their ImageListFolder needs.

ARM="${ARM:?set ARM=hpm, mae or segpool}"
EPOCHS="${EPOCHS:-500}"
SEED="${SEED:-0}"
LINKS="${LINKS:-8}"
# DATASET=imagenet1k (added 2026-11-26) trains on ImageNet-1k with GPUS ranks of 64
# images, accumulating to the same effective batch of 256; hpm_data/imagenet1k/train.txt
# lists images in the SAM 2 cache's order. stl10 runs get exactly the old command.
DATASET="${DATASET:-stl10}"
GPUS="${GPUS:-1}"
case "${DATASET}:${GPUS}" in
  stl10:1) DATA_DIR=stl10_unlabeled ;;
  imagenet1k:1|imagenet1k:2|imagenet1k:4) DATA_DIR=imagenet1k ;;
  *) echo "unsupported DATASET=${DATASET} GPUS=${GPUS}"; exit 1 ;;
esac
ACCUM=$(( 4 / GPUS ))
if [[ "${HPM_ORIG_LINK:-0}" == 1 ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
SCRIPT="${REPO_ROOT}/scripts/slurm/hpm_orig_pretrain.sbatch"
EXT="/scratch/${USER}/unimask_runs/external"
# SUFFIX names a variant of an arm (e.g. SUFFIX=_lam0 with SHRINKAGE=0). It goes into
# the run directory and the job name; without it a variant would resume from, and
# overwrite, the arm's main run in ${ARM}${EPOCHS}_stl10_s${SEED}.
SUFFIX="${SUFFIX:-}"
if [[ -n "${SEG_CACHE:-}" && "${SEG_CACHE}" != auto && -z "${SUFFIX}" ]]; then
  echo "refusing: SEG_CACHE=${SEG_CACHE} needs a SUFFIX (e.g. SUFFIX=_slic)"; exit 1
fi
if [[ "${ARM}" == segpool && "${SHRINKAGE:-0.5}" != 0.5 && -z "${SUFFIX}" ]]; then
  echo "refusing: SHRINKAGE=${SHRINKAGE} needs a SUFFIX (e.g. SUFFIX=_lam${SHRINKAGE})"; exit 1
fi
OUT_DIR="${EXT}/hpm_orig/${ARM}${EPOCHS}${SUFFIX}_${DATASET}_s${SEED}"
EXPERIMENT="${ARM}_${DATASET}_ep${EPOCHS}"
DATA_ARGS=()
[[ "${DATASET}" != stl10 ]] && DATA_ARGS=(--seg_dataset "${DATASET}")
JOBNAME="hpm-orig-${ARM}${EPOCHS}${SUFFIX}-s${SEED}"
[[ "${DATASET}" != stl10 ]] && JOBNAME="hpm-orig-${DATASET}-${ARM}${EPOCHS}${SUFFIX}-s${SEED}"
RESOURCES=()
(( GPUS > 1 )) && RESOURCES=(--gres="gpu:${GPUS}" --cpus-per-task="${CPUS:-24}" --mem="${MEM:-120G}")
# ImageNet loading needs ~12 CPUs per GPU (2026-11-26 smoke: 6 per GPU left each step
# up to half waiting on data, ~49 img/s/GPU). Only a40 / a100 nodes have that share.
[[ -n "${CONSTRAINT:-}" ]] && RESOURCES+=(--constraint="${CONSTRAINT}")
# NICE lowers this run below the user's other jobs (2026-12-05: TIP-extension runs are
# lowest priority). AFTER=<jobid> holds every link until that job ends (serial lanes).
[[ -n "${NICE:-}" ]] && RESOURCES+=(--nice="${NICE}")
DEP=singleton
[[ -n "${AFTER:-}" ]] && DEP="singleton,afterany:${AFTER}"
MODEL=mae_vit_base_patch16_dec512d8b
PY="/scratch/${USER}/.conda/envs/hpm_orig/bin/python"

case "${ARM}" in
  hpm) ARM_ARGS=(--learning_loss --relative) ;;
  mae) ARM_ARGS=(--no_learning_loss) ;;
  segpool) ARM_ARGS=(--learning_loss --relative --segpool_shrinkage "${SHRINKAGE:-0.5}"
                    --seg_cache "${SEG_CACHE:-auto}") ;;
  # shape controls: plain MAE with a non-learned mask of the same budget (controls_hpm.py)
  block) ARM_ARGS=(--no_learning_loss --mask_source block) ;;
  segment_random) ARM_ARGS=(--no_learning_loss --mask_source segment_random --seg_cache "${SEG_CACHE:-auto}") ;;
  *)   echo "ARM must be hpm, mae, segpool, block or segment_random"; exit 1 ;;
esac

if [[ "${HPM_ORIG_LINK:-0}" != 1 ]]; then
  mkdir -p "${OUT_DIR}" "${REPO_ROOT}/logs"
  echo "run   ${OUT_DIR}"
  for (( i = 1; i <= LINKS; i++ )); do
    id=$(cd "${REPO_ROOT}" && sbatch --parsable -J "${JOBNAME}" "${RESOURCES[@]}" \
         --dependency="${DEP}" --export=ALL,HPM_ORIG_LINK=1 "${SCRIPT}") || exit 1
    # A --constraint makes the submit plugin reroute the job to the per-type partitions
    # (gpu-a40, gpu-a6000, ...), whose queues are far slower; on 2026-11-27 every link sat
    # ~12 h there, then started within minutes once moved back. The constraint is kept.
    scontrol update JobId="${id}" Partition=gpu 2>/dev/null || true
    echo "link ${i}/${LINKS}  job ${id}"
  done
  exit 0
fi

FINAL="${OUT_DIR}/$(printf '%s_%s_%04d.pth' "${MODEL}" "${EXPERIMENT}" $(( EPOCHS - 1 )))"
if [[ -f "${FINAL}" ]]; then
  echo "run already complete (${FINAL}); nothing to do"
  exit 0
fi

# Loader workers follow the allocation: one CPU for the main process, at most 10
# (the original setting at 12 CPUs). Links were resized to 6 CPUs on 2026-10-05 so
# they fit an a6000's per-GPU share; loading speed only, the training is unchanged.
# Per rank with several GPUs: the allocation's CPUs split over GPUS processes.
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-11} / GPUS - 1 )); (( WORKERS > 10 )) && WORKERS=10
echo "host  $(hostname)  job ${SLURM_JOB_ID}  $(nvidia-smi --query-gpu=name --format=csv,noheader)  workers ${WORKERS}"
cd "${REPO_ROOT}/baselines/hpm" || exit 1
"${PY}" -m torch.distributed.launch --nproc_per_node="${GPUS}" --master_port=$(( 20000 + SLURM_JOB_ID % 20000 )) \
  main_pretrain.py \
  --batch_size 64 --accum_iter "${ACCUM}" \
  --model "${MODEL}" --input_size 224 --token_size 14 --mask_ratio 0.75 \
  --epochs "${EPOCHS}" --warmup_epochs 40 \
  --blr 1.5e-4 --weight_decay 0.05 \
  --data_path "${EXT}/hpm_data/${DATA_DIR}" \
  --output_dir "${OUT_DIR}" --log_dir "${OUT_DIR}/tb" \
  --experiment "${EXPERIMENT}" --seed "${SEED}" --num_workers "${WORKERS}" \
  "${ARM_ARGS[@]}" "${DATA_ARGS[@]}"
