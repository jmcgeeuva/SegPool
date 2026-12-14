#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --constraint=a40|a100
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# ImageNet-1k evaluation (k-NN, linear probe, end-to-end fine-tuning) of the ViT-B/16
# encoders pre-trained for 200 epochs on ImageNet-1k with the ORIGINAL HPM code
# (hpm_orig_pretrain.sbatch DATASET=imagenet1k GPUS=4), using HPM's own eval scripts
# (baselines/hpm/main_knn.py, main_linprob.py, main_finetune.py) in their env
# (/scratch/$USER/.conda/envs/hpm_orig). TIP extension; LOWEST priority on this account:
# every job is submitted with --nice (default 400000).
#
# RUN IT WITH bash, NOT sbatch -- it submits jobs itself.
#
#   LANE=1 bash scripts/slurm/hpm_orig_in1k_eval.sbatch
#       the whole serial lane: kNN x {mae,hpm,segpool}, then linprob x 3, then finetune x 3.
#       Every link of a task waits (afterany) for the last link of the task before it, so at
#       most one job of the lane runs at a time. AFTER=<jobid> holds the first task too.
#   ARM=segpool TASK=linprob bash scripts/slurm/hpm_orig_in1k_eval.sbatch   # one task
#   SMOKE=1 bash scripts/slurm/hpm_orig_in1k_eval.sbatch
#       one 1-GPU job on hpm_data/imagenet1k_smoke (8 train imgs/class, 2000 val imgs):
#       kNN for all three arms, then linprob and finetune for segpool (1 epoch, then a
#       resumed 2nd epoch to test resume). SMOKE_TASKS="linprob" (any of knn linprob finetune)
#       runs only those parts.
#
# Each task is a chain of LINKS 12 h singleton links that resume (linprob: checkpoint.pth,
# finetune: *_temp.pth). The link that finds its task complete cancels the task's still
# pending links, so empty links do not hold up the lane.
#
# Recipes = HPM's scripts/{knn,linprob,finetune_base}.sh; only GPUs, data paths and workers changed:
#   knn      1 GPU (as knn.sh; main_knn.py gathers no features across ranks), batch 128,
#            cls token, 256-resize/224-center-crop, k in {10,20,100,200}, T=0.07
#   linprob  4 GPUs x 512 = 2048 (= linprob.sh), 100 epochs, SGD m0.9, blr 1e-3, wd 0,
#            warmup 10, cls token, BN(affine=False) + linear head
#   finetune 4 GPUs x 48 x accum 2 = 384 (= finetune_base.sh's 8 x 48), 100 epochs, warmup 5,
#            blr 5e-4, layer decay 0.8, wd 0.05, drop path 0.1, reprob 0.25, mixup 0.8,
#            cutmix 1.0, (defaults) RandAug rand-m9-mstd0.5-inc1, smoothing 0.1, global pool
# Bug fixes to their eval code (not recipe changes) are marked "[fix]" in the three main_*.py and
# util/crop.py, saved as /scratch/$USER/unimask_runs/external/hpm_eval_fixes.patch.
# Data: hpm_data/imagenet1k_eval (train -> CLS-LOC train, val -> CLS-LOC val, val.txt from
# Kaggle LOC_val_solution.csv; see its README.txt). Output: in1k_eval/<arm>_<task>/.

PY="/scratch/${USER}/.conda/envs/hpm_orig/bin/python"
EXT="/scratch/${USER}/unimask_runs/external"
OUT_ROOT="/scratch/${USER}/unimask_runs/segpool_pretrain/in1k_eval"
NICE="${NICE:-400000}"
if [[ "${HPM_EVAL_LINK:-0}" == 1 ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
SCRIPT="${REPO_ROOT}/scripts/slurm/hpm_orig_in1k_eval.sbatch"

ckpt_of() {  # pre-trained checkpoint (epoch 199 of 200) of an arm
  ls "${EXT}/hpm_orig/${1}200_imagenet1k_s0/"mae_vit_base_patch16_dec512d8b_${1}_imagenet1k_ep200_0199.pth
}

# submit ARM TASK -> prints the id of the task's last link
submit_task() {
  local arm=$1 task=$2 links res=() dep=singleton id i
  case "${task}" in
    knn)      links=${LINKS:-1}; res=(--gres=gpu:1 --cpus-per-task=24 --mem=120G) ;;
    linprob)  links=${LINKS:-4}; res=(--gres=gpu:4 --cpus-per-task=48 --mem=180G) ;;
    finetune) links=${LINKS:-8}; res=(--gres=gpu:4 --cpus-per-task=48 --mem=180G) ;;
    *) echo "TASK must be knn, linprob or finetune" >&2; return 1 ;;
  esac
  [[ -n "${AFTER:-}" ]] && dep="singleton,afterany:${AFTER}"
  mkdir -p "${OUT_ROOT}/${arm}_${task}" "${REPO_ROOT}/logs"
  for (( i = 1; i <= links; i++ )); do
    id=$(cd "${REPO_ROOT}" && sbatch --parsable -J "in1k-eval-${arm}-${task}" "${res[@]}" \
         --nice="${NICE}" --dependency="${dep}" \
         --export=ALL,HPM_EVAL_LINK=1,ARM="${arm}",TASK="${task}",SMOKE=0 "${SCRIPT}") || return 1
    # A --constraint makes the submit plugin reroute the job to the slow per-type partitions.
    scontrol update JobId="${id}" Partition=gpu 2>/dev/null || true
    echo "  ${arm}_${task} link ${i}/${links}  job ${id}" >&2
  done
  echo "${id}"
}

if [[ "${HPM_EVAL_LINK:-0}" != 1 ]]; then
  if [[ "${SMOKE:-0}" == 1 ]]; then
    mkdir -p "${REPO_ROOT}/logs"
    id=$(cd "${REPO_ROOT}" && sbatch --parsable -J in1k-eval-smoke --gres=gpu:1 --cpus-per-task=12 \
         --mem=64G --time=2:00:00 --nice="${NICE}" \
         --export=ALL,HPM_EVAL_LINK=1,SMOKE=1 "${SCRIPT}") || exit 1
    scontrol update JobId="${id}" Partition=gpu 2>/dev/null || true
    echo "smoke job ${id}"
  elif [[ "${LANE:-0}" == 1 ]]; then
    for task in knn linprob finetune; do
      for arm in mae hpm segpool; do
        AFTER=$(LINKS= submit_task "${arm}" "${task}") || exit 1
        echo "${arm}_${task} last link ${AFTER}"
      done
    done
  else
    submit_task "${ARM:?set ARM=mae, hpm or segpool}" "${TASK:?set TASK=knn, linprob or finetune}" || exit 1
  fi
  exit 0
fi

# ------------------------------------------------------------------ inside a job
GPUS=$(nvidia-smi -L | wc -l)
# Loader workers per rank: the allocation's CPUs split over the ranks, one left for the main process.
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-12} / GPUS - 1 )); (( WORKERS > 23 )) && WORKERS=23
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
echo "host  $(hostname)  job ${SLURM_JOB_ID}  ${GPUS} x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  workers ${WORKERS}"
cd "${REPO_ROOT}/baselines/hpm" || exit 1
launch() { "${PY}" -m torch.distributed.launch --nproc_per_node="${GPUS}" --master_port="${PORT}" "$@"; }

# run_task ARM TASK DATA OUT EPOCHS ACCUM -> runs (or resumes) one task
run_task() {
  local arm=$1 task=$2 data=$3 out=$4 epochs=$5 accum=$6 ckpt
  ckpt=$(ckpt_of "${arm}") || return 1
  mkdir -p "${out}"
  case "${task}" in
    knn)
      launch main_knn.py --batch_size 128 --model vit_base_patch16 --finetune "${ckpt}" \
        --data_path "${data}" --nb_classes 1000 --output_dir "${out}" --num_workers "${WORKERS}" \
        2>&1 | tee "${out}/knn.log"
      return "${PIPESTATUS[0]}" ;;
    linprob)
      launch main_linprob.py --batch_size 512 --model vit_base_patch16 --finetune "${ckpt}" \
        --epochs "${epochs}" --blr 1e-3 --weight_decay 0.0 --dist_eval \
        --data_path "${data}" --nb_classes 1000 \
        --output_dir "${out}" --log_dir "${out}/tb" --num_workers "${WORKERS}" ;;
    finetune)
      launch main_finetune.py --batch_size 48 --accum_iter "${accum}" --model vit_base_patch16 \
        --finetune "${ckpt}" --epochs "${epochs}" --warmup_epochs 5 \
        --blr 5e-4 --layer_decay 0.8 --weight_decay 0.05 \
        --drop_path 0.1 --reprob 0.25 --mixup 0.8 --cutmix 1.0 --dist_eval \
        --data_path "${data}" --nb_classes 1000 \
        --output_dir "${out}" --log_dir "${out}/tb" --experiment "${arm}_in1k_ft" \
        --num_workers "${WORKERS}" ;;
  esac
}

# task_done ARM TASK OUT EPOCHS -> success when the task has finished
task_done() {
  case "$2" in
    knn)      grep -q "200-NN classifier result" "$3/knn.log" 2>/dev/null ;;
    linprob)  grep -q "\"epoch\": $(( $4 - 1 ))," "$3/log.txt" 2>/dev/null ;;
    finetune) [[ -f "$3/$(printf 'vit_base_patch16_%s_in1k_ft_%04d.pth' "$1" $(( $4 - 1 )))" ]] ;;
  esac
}

if [[ "${SMOKE}" == 1 ]]; then
  DATA="${EXT}/hpm_data/imagenet1k_smoke"
  S="${OUT_ROOT}/smoke"
  T=" ${SMOKE_TASKS:-knn linprob finetune} "  # e.g. SMOKE_TASKS=linprob re-runs one part
  if [[ "${T}" == *" knn "* ]]; then
    for arm in mae hpm segpool; do
      rm -rf "${S}/${arm}_knn"
      echo "=== smoke knn ${arm}"; run_task "${arm}" knn "${DATA}" "${S}/${arm}_knn" 0 1 || echo "SMOKE FAIL knn ${arm}"
    done
  fi
  for task in linprob finetune; do
    [[ "${T}" == *" ${task} "* ]] || continue
    rm -rf "${S}/segpool_${task}"
    for ep in 1 2; do  # epoch 2 resumes from the epoch-1 checkpoint
      echo "=== smoke ${task} segpool epochs=${ep}"; run_task segpool "${task}" "${DATA}" "${S}/segpool_${task}" "${ep}" 1 || echo "SMOKE FAIL ${task}"
    done
  done
  exit 0
fi

OUT="${OUT_ROOT}/${ARM}_${TASK}"
DATA="${EXT}/hpm_data/imagenet1k_eval"
EPOCHS=100; ACCUM=1
[[ "${TASK}" == finetune ]] && ACCUM=$(( 8 / GPUS ))  # effective batch 48 x 8 = 384, as finetune_base.sh
if ! task_done "${ARM}" "${TASK}" "${OUT}" "${EPOCHS}"; then
  run_task "${ARM}" "${TASK}" "${DATA}" "${OUT}" "${EPOCHS}" "${ACCUM}"
  echo "exit $?"
fi
if task_done "${ARM}" "${TASK}" "${OUT}" "${EPOCHS}"; then
  echo "task complete (${OUT}); cancelling its pending links"
  squeue -h -u "${USER}" -n "${SLURM_JOB_NAME}" -t PENDING -o %i | grep -vx "${SLURM_JOB_ID}" | xargs -r scancel
fi
