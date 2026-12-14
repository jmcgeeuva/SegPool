#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --constraint=a40|a100
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# ADE20K semantic segmentation (UperNet, mmseg v0.30.0) for the ViT-B/16 encoders pre-trained
# 200 ep on ImageNet-1k with the ORIGINAL HPM code (TIP extension, lowest priority).
# Env: /scratch/$USER/.conda/envs/seg_ade (torch 1.13.1+cu117, mmcv-full 1.7.2, mmseg 0.30.0
# editable from scripts/evaluation/ade20k/mmsegmentation @ v0.30.0).
# Config: scripts/evaluation/ade20k/configs/upernet_hpm-vitb_ade20k_80k.py = mmseg configs/mae (the one the
# HPM README points to) at 80k iters, 4 GPUs x 4 = batch 16 (HPM's 200-ep rows use 80k).
# Backbone weights: scripts/evaluation/ade20k/convert_hpm_to_mmseg.py (encoder only, beit2mmseg key names),
# written to ${OUT_ROOT}/pretrained/<arm>200_imagenet1k_s0_ep200_mmseg.pth.
#
# RUN IT WITH bash, NOT sbatch -- it submits LINKS singleton 12 h jobs per arm; each link
# resumes from latest.pth in the run dir (mmseg --auto-resume, checkpoint every 4k iters).
#
#   ARMS="segpool hpm mae" bash scripts/slurm/ade20k_upernet.sbatch   # one serial lane:
#        every link of arm k waits (afterany) for all links of arm k-1, so at most one
#        4-GPU job runs at a time. AFTER=<jobid> holds the first arm behind another job.
#   SMOKE=1 ARMS=hpm bash scripts/slurm/ade20k_upernet.sbatch          # 1 GPU, 300 iters,
#        eval on 20 val images, output in ${OUT_ROOT}/smoke_<arm>/
#
# Every job gets --nice=${NICE:-400000}; after each sbatch the job is moved back to
# Partition=gpu (the submit plugin reroutes --constraint jobs to slow per-type partitions).
# When an arm is complete, its link cancels the arm's own still-pending links (same job name).

ARMS="${ARMS:-segpool hpm mae}"
SMOKE="${SMOKE:-0}"
LINKS="${LINKS:-3}"
NICE="${NICE:-400000}"
OUT_ROOT="/scratch/${USER}/unimask_runs/segpool_pretrain/ade20k"
PY="/scratch/${USER}/.conda/envs/seg_ade/bin/python"
if [[ "${ADE_LINK:-0}" == 1 ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
SCRIPT="${REPO_ROOT}/scripts/slurm/ade20k_upernet.sbatch"
SEG="${REPO_ROOT}/scripts/evaluation/ade20k"
CONFIG="${SEG}/configs/upernet_hpm-vitb_ade20k_80k.py"
MAX_ITERS=80000

# ---------------------------------------------------------------- submitter
if [[ "${ADE_LINK:-0}" != 1 ]]; then
  mkdir -p "${REPO_ROOT}/logs" "${OUT_ROOT}/pretrained"
  if [[ "${SMOKE}" == 1 ]]; then
    RES=(--gres=gpu:1 --cpus-per-task=8 --mem=48G --time=01:30:00); N=1
  else
    RES=(--gres=gpu:4 --cpus-per-task=24 --mem=120G); N="${LINKS}"
  fi
  prev="${AFTER:-}"
  for arm in ${ARMS}; do
    src=$(ls /scratch/${USER}/unimask_runs/external/hpm_orig/${arm}200_imagenet1k_s0/*_0199.pth) || exit 1
    pre="${OUT_ROOT}/pretrained/${arm}200_imagenet1k_s0_ep200_mmseg.pth"
    [[ -f "${pre}" ]] || "${PY}" -W ignore "${SEG}/convert_hpm_to_mmseg.py" "${src}" "${pre}" || exit 1
    name="ade20k-upernet-${arm}"; [[ "${SMOKE}" == 1 ]] && name="ade20k-smoke-${arm}"
    dep=singleton; [[ -n "${prev}" ]] && dep="singleton,afterany:${prev}"
    ids=()
    for (( i = 1; i <= N; i++ )); do
      id=$(cd "${REPO_ROOT}" && sbatch --parsable -J "${name}" "${RES[@]}" --nice="${NICE}" \
           --dependency="${dep}" --export=ALL,ADE_LINK=1,ARM="${arm}",SMOKE="${SMOKE}" "${SCRIPT}") || exit 1
      scontrol update JobId="${id}" Partition=gpu 2>/dev/null || true
      echo "${arm} link ${i}/${N}  job ${id}  dep ${dep}"
      ids+=("${id}")
    done
    prev=$(IFS=:; echo "${ids[*]}")
  done
  exit 0
fi

# ---------------------------------------------------------------- one link
ARM="${ARM:?}"
PRE="${OUT_ROOT}/pretrained/${ARM}200_imagenet1k_s0_ep200_mmseg.pth"
GPUS=$(nvidia-smi -L | wc -l)
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
echo "host $(hostname)  job ${SLURM_JOB_ID}  gpus ${GPUS}  $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "${SEG}/mmsegmentation" || exit 1
set -o pipefail
export PYTHONWARNINGS=ignore

if [[ "${SMOKE}" == 1 ]]; then
  OUT="${OUT_ROOT}/smoke_${ARM}"; mkdir -p "${OUT}"
  ls "/scratch/${USER}/datasets/ade20k/ADEChallengeData2016/images/validation" | head -20 | sed 's/\.jpg$//' > "${OUT}/val20.txt"
  "${PY}" -m torch.distributed.launch --nproc_per_node=1 --master_port="${PORT}" tools/train.py "${CONFIG}" \
    --launcher pytorch --work-dir "${OUT}" --seed 0 \
    --cfg-options model.pretrained="${PRE}" data.samples_per_gpu=4 runner.max_iters=300 \
      log_config.interval=20 evaluation.interval=300 checkpoint_config.interval=300 \
      data.val.split="${OUT}/val20.txt" data.test.split="${OUT}/val20.txt"
  exit $?
fi

OUT="${OUT_ROOT}/${ARM}"; mkdir -p "${OUT}"
done_cleanup() {  # cancel this arm's own pending links (same name, own user only)
  scancel --user="${USER}" --name="${SLURM_JOB_NAME}" --state=PENDING 2>/dev/null || true
}
if [[ -f "${OUT}/final_eval.done" ]]; then echo "already complete"; done_cleanup; exit 0; fi

if [[ ! -f "${OUT}/iter_${MAX_ITERS}.pth" ]]; then
  "${PY}" -m torch.distributed.launch --nproc_per_node="${GPUS}" --master_port="${PORT}" tools/train.py "${CONFIG}" \
    --launcher pytorch --work-dir "${OUT}" --seed 0 --auto-resume \
    --cfg-options model.pretrained="${PRE}" data.samples_per_gpu=$(( 16 / GPUS )) || exit 1
fi
# Final single-scale mIoU of the last iterate (what MAE/BEiT/HPM report), full val set.
"${PY}" -m torch.distributed.launch --nproc_per_node="${GPUS}" --master_port=$(( PORT + 1 )) tools/test.py "${CONFIG}" \
  "${OUT}/iter_${MAX_ITERS}.pth" --launcher pytorch --eval mIoU 2>&1 | tee "${OUT}/final_eval.log" || exit 1
grep -q "mIoU" "${OUT}/final_eval.log" && touch "${OUT}/final_eval.done"
done_cleanup
