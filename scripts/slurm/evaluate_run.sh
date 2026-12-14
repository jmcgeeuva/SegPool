#!/bin/bash
# Submit every evaluation of one pre-training run: convert, then probe, transfer and fine-tune.
#
#   bash scripts/slurm/evaluate_run.sh <run> [job id to wait for]
#   bash scripts/slurm/evaluate_run.sh segpool500_stl10_s0
#
# Results: $SEGPOOL_RUNS/{probe,transfer}/<run>/ and $SEGPOOL_RUNS/finetune/<run>_cifar100/.
# EPOCH (default 499) selects another checkpoint. Conversion needs no GPU; set CPU_PARTITION if your
# cluster has a separate CPU partition.
source scripts/slurm/common.sh
RUN="${1:?usage: evaluate_run.sh <run> [job id]}"; EPOCH="${EPOCH:-499}"
ENCODER="${SEGPOOL_RUNS}/pretrain/${RUN}/encoder_$(printf '%04d' "${EPOCH}").pt"
OPTIONS=(--job-name="segpool-convert-${RUN}")
[[ -n "${2:-}" ]] && OPTIONS+=(--dependency="afterany:$2")
[[ -n "${CPU_PARTITION:-}" ]] && OPTIONS+=(--partition="${CPU_PARTITION}")
convert=$(unset SBATCH_CONSTRAINT; submit "${OPTIONS[@]}" scripts/slurm/convert.sbatch "${RUN}" "${EPOCH}") || exit 1
echo "${RUN}: convert ${convert}"

evaluate() {  # evaluate <job file> <output folder>
  local id
  id=$(submit --job-name="segpool-$1-${RUN}" --dependency="afterok:${convert}" \
       "scripts/slurm/$1.sbatch" "${ENCODER}" "${SEGPOOL_RUNS}/$2") || exit 1
  echo "  $1 ${id}"
}
evaluate probe    "probe/${RUN}"
evaluate transfer "transfer/${RUN}"
evaluate finetune "finetune/${RUN}_cifar100"
