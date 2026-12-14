#!/bin/bash
# Queue the standard evaluation of one original-HPM-code run, to start when its
# training chain ends:
#
#   bash scripts/slurm/hpm_orig_eval_chain.sh <arm> <run_name> <tag> <last_link_job_id>
#   e.g. bash scripts/slurm/hpm_orig_eval_chain.sh segpool segpool500_stl10_s1 segpoolorig500_s1 23466018
#
# convert (afterany: last link)  ->  afterok:  probe (C10/C100/Flowers linear + kNN)
#                                              transfer suite on C100/Flowers: full, low-shot,
#                                                occlusion (pixel + token drop)
#                                              fine-tune CIFAR-100, fine-tune seed 0
# Same configs and output layout as the seed-0 runs (segpool_pretrain/{evals,transfer,finetune}).
# If training did not reach epoch 499 the convert job fails and nothing else runs.
set -euo pipefail
ARM="${1:?arm}"; RUN_NAME="${2:?run name}"; TAG="${3:?tag}"; LAST="${4:?last link job id}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "${REPO_ROOT}"
RUN="/scratch/${USER}/unimask_runs/external/hpm_orig/${RUN_NAME}"
OUT="/scratch/${USER}/unimask_runs/segpool_pretrain"
# ImageNet runs: EPOCH=199 CFG=<in1k config> FT_SETS="cifar10 cifar100 flowers102" (as poster panel D).
EPOCH="${EPOCH:-499}"; E4=$(printf '%04d' "${EPOCH}")
CFG="${CFG:-${REPO_ROOT}/configs/eval/stl10_eval.json}"   # the config every seed-0 orig eval used
FT_SETS="${FT_SETS:-cifar100}"
CKPT="${RUN}/converted_epoch${E4}.pt"
conv=$(sbatch --parsable --time=02:00:00 -J "convert-${TAG}" --dependency=afterany:${LAST} \
       scripts/slurm/hpm_orig_convert_wait.sbatch "${ARM}" "${EPOCH}" "${RUN_NAME}")
probe=$(sbatch --parsable -J "probe-${TAG}" --dependency=afterok:${conv} \
        scripts/slurm/eval.sbatch "${CFG}" "${CKPT}" "${OUT}/evals/${TAG}_epoch${E4}")
tr=$(sbatch --parsable -J "transfer-${TAG}" --dependency=afterok:${conv} \
     scripts/slurm/transfer_suite.sbatch "${CFG}" "${CKPT}" "${OUT}/transfer/${TAG}_epoch${E4}" \
     --datasets cifar100,flowers102 --lowshot --occlusion --occlusion-mode both)
ft=""
for ds in ${FT_SETS}; do
  fcfg="${CFG}"; seeds="0"
  # Flowers fine-tunes use the 100-epoch recipe and 3 seeds, as the poster's ImageNet runs did.
  [[ "${ds}" == flowers102 ]] && fcfg="$(dirname "${CFG}")/finetune_flowers102.yaml" && seeds="0 1 2"
  for k in ${seeds}; do
    ft+=" $(sbatch --parsable --export=ALL -J "ft-${TAG}-${ds}-s${k}" --dependency=afterok:${conv} \
           scripts/slurm/finetune.sbatch "${fcfg}" "${CKPT}" "${OUT}/finetune/${TAG}_epoch${E4}_${ds}_seed${k}" \
           "${ds}" --set seed=${k})"
  done
done
# GPU jobs get rerouted to the slow per-type partitions by the submit plugin; move them back.
for j in ${probe} ${tr} ${ft}; do scontrol update JobId="${j}" Partition=gpu 2>/dev/null || true; done
# NICE=<n> ranks the whole chain below the user's other jobs (TIP-extension runs, 2026-12-05).
if [[ -n "${NICE:-}" ]]; then
  for j in ${conv} ${probe} ${tr} ${ft}; do scontrol update JobId="${j}" Nice="${NICE}" || true; done
fi
echo "${TAG}: convert ${conv}  probe ${probe}  transfer ${tr}  finetune${ft}"
