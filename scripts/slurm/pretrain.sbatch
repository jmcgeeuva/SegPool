#!/bin/bash
#SBATCH --job-name=segpool-pretrain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#
# Pre-train one ViT-B/16 in HPM's code with HPM's recipe. The run resumes from its last epoch, so
# submit this again when the time limit ends it; pretrain.sh submits the whole chain at once.
#
#   ARM=segpool SEED=0 sbatch scripts/slurm/pretrain.sbatch      (without Slurm: ARM=segpool bash ...)
#
#   ARM       mae | hpm | segpool | block | segment_random
#   LAMBDA    SegPool's lambda (default 0.5)
#   REGIONS   region cache directory (default: the SAM 2 cache)
#   SUFFIX    names a variant; required when LAMBDA or REGIONS is changed, e.g. _lam0, _slic
#   SEED (0), EPOCHS (500), GPUS (1)
#
# Output: $SEGPOOL_RUNS/pretrain/<ARM><EPOCHS><SUFFIX>_stl10_s<SEED>/
source scripts/slurm/common.sh
need_python PRETRAIN_PYTHON
ARM="${ARM:?set ARM=mae, hpm, segpool, block or segment_random}"
LAMBDA="${LAMBDA:-0.5}"; REGIONS="${REGIONS:-auto}"; SUFFIX="${SUFFIX:-}"
SEED="${SEED:-0}"; EPOCHS="${EPOCHS:-500}"; GPUS="${GPUS:-1}"
if [[ ( "${LAMBDA}" != 0.5 || "${REGIONS}" != auto ) && -z "${SUFFIX}" ]]; then
  echo "LAMBDA and REGIONS variants need a SUFFIX, or they would resume from the main run"; exit 1
fi
case "${ARM}" in
  mae)            METHOD=(--no_learning_loss) ;;
  hpm)            METHOD=(--learning_loss --relative) ;;
  segpool)        METHOD=(--learning_loss --relative --segpool_shrinkage "${LAMBDA}" --seg_cache "${REGIONS}") ;;
  block)          METHOD=(--no_learning_loss --mask_source block) ;;
  segment_random) METHOD=(--no_learning_loss --mask_source segment_random --seg_cache "${REGIONS}") ;;
  *) echo "unknown ARM ${ARM}"; exit 1 ;;
esac

MODEL=mae_vit_base_patch16_dec512d8b
EXPERIMENT="${ARM}_stl10_ep${EPOCHS}"
OUT="${SEGPOOL_RUNS}/pretrain/${ARM}${EPOCHS}${SUFFIX}_stl10_s${SEED}"
LAST="${OUT}/$(printf '%s_%s_%04d.pth' "${MODEL}" "${EXPERIMENT}" $(( EPOCHS - 1 )))"
[[ -f "${LAST}" ]] && { echo "already complete: ${LAST}"; exit 0; }
mkdir -p "${OUT}"
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-12} / GPUS - 1 )); (( WORKERS > 10 )) && WORKERS=10

# The effective batch size is 256: 64 per GPU x accumulation steps x GPUs.
"${PRETRAIN_PYTHON}" -m torch.distributed.launch --nproc_per_node="${GPUS}" --master_port="$(free_port)" \
  main_pretrain.py --model "${MODEL}" --input_size 224 --token_size 14 --mask_ratio 0.75 \
  --batch_size 64 --accum_iter $(( 4 / GPUS )) --epochs "${EPOCHS}" --warmup_epochs 40 \
  --blr 1.5e-4 --weight_decay 0.05 \
  --data_path "${SEGPOOL_DATA}/stl10_png" --output_dir "${OUT}" --log_dir "${OUT}/tb" \
  --experiment "${EXPERIMENT}" --seed "${SEED}" --num_workers "${WORKERS}" \
  "${METHOD[@]}"
