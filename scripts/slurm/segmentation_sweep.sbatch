#!/bin/bash
#SBATCH --job-name=unimask-segsweep
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# One backbone per task, so the sweep costs the SLOWEST model rather than their
# sum. The SAM family dominates -- minutes against the YOLO variants' seconds --
# so serially this was several times longer than it needed to be.
#
# `sam2` replaces `sam` in the default list: same class-agnostic hierarchy, far
# fewer redundant fragments. `--backbone sam` is still reachable for comparison.
#SBATCH --time=01:00:00
#SBATCH --array=0-7%8
#SBATCH --output=logs/segsweep-%A_%a.out
#SBATCH --error=logs/segsweep-%A_%a.out
#
# Every segmentation backbone over one dataset, one array task each.
#
#   sbatch scripts/slurm/segmentation_sweep.sbatch flowers102
#   sbatch scripts/slurm/segmentation_sweep.sbatch stl10 --num-images 8
#   BACKBONES="semantic slic" sbatch --array=0-1%2 \
#       scripts/slurm/segmentation_sweep.sbatch flowers102
#
# THE ARRAY RANGE MUST MATCH THE BACKBONE COUNT. The default is eight of each.
# Override BACKBONES and you must override --array too; a task index past the
# end exits cleanly rather than silently running the wrong model.
#
# Layout:
#
#   runs/analysis/<dataset>/array<jobid>/<backbone>/
#       meta.json  stats.txt
#       <backbone>_preview.png     segments against the 16px patch grid
#       <backbone>_pooling.png     the five-panel pooled-loss figure
#
# Keyed on SLURM_ARRAY_JOB_ID rather than a timestamp: array tasks start at
# different times, so `date` inside the task would scatter one sweep across five
# folders. The array job id is shared by every task and unique per submission,
# which is the property the timestamp was there to provide.

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

DATASET="${1:?usage: segmentation_sweep.sbatch <dataset> [extra args]}"
shift || true

# Weights are all staged locally; a compute node here may have no outbound
# network, so a cache miss would hang rather than download.
export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_OFFLINE=1

read -ra BACKBONE_LIST <<< "${BACKBONES:-sam2 yolo yoloe semantic segformer yolosem panoptic slic}"

# Offset by TASK_MIN so both --array=0-4 and --array=1-5 index correctly. Slurm
# sets TASK_MIN to the lowest index in the array, so this needs no assumption
# about which convention the caller used.
TASK="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"
INDEX=$(( TASK - ${SLURM_ARRAY_TASK_MIN:-0} ))

if (( INDEX < 0 || INDEX >= ${#BACKBONE_LIST[@]} )); then
  echo "task ${TASK} (index ${INDEX}) is outside the ${#BACKBONE_LIST[@]} " \
       "configured backbones: ${BACKBONE_LIST[*]}"
  echo "nothing to do -- check that --array matches BACKBONES"
  exit 0
fi

BACKBONE="${BACKBONE_LIST[${INDEX}]}"
ROOT="runs/analysis/${DATASET}/array${SLURM_ARRAY_JOB_ID:-local}"
# SHRINKAGE goes in the folder name: the same backbone at a different lambda
# is a different result, not a rerun, and must not land on top of the previous
# one. Unset means the script default (0.0: shrinkage off).
SUFFIX=""
[ -n "${SHRINKAGE:-}" ] && SUFFIX="_lam${SHRINKAGE}"
export UNIMASK_ANALYSIS_DIR="${ROOT}/${BACKBONE}${SUFFIX}"
[ -n "${SHRINKAGE:-}" ] && EXTRA_GLOBAL=(--shrinkage "${SHRINKAGE}") || EXTRA_GLOBAL=()
mkdir -p "${UNIMASK_ANALYSIS_DIR}"

echo "dataset     ${DATASET}"
echo "backbone    ${BACKBONE}   (task ${TASK}, index ${INDEX} of ${#BACKBONE_LIST[@]})"
echo "output      ${UNIMASK_ANALYSIS_DIR}"
echo

# Per-backbone defaults the shared flags cannot express. YOLOE at the 0.25
# default returns only a handful of regions; 0.10 is what makes it comparable.
EXTRA=()
[ "${BACKBONE}" = "yoloe" ] && EXTRA=(--yolo-conf 0.10)
# slic needs no GPU and no weights; everything else does.
[ "${BACKBONE}" = "slic" ] && echo "note: slic uses no weights and no GPU"

# A backbone failing now fails only its own task -- the others are separate
# allocations and are unaffected. Both modes are still guarded so that a
# failure in one figure does not cost the other.
status=0
for MODE in "" "--with-loss-profile"; do
  # shellcheck disable=SC2086
  launch 1 scripts/segmentation/sam_preview.py \
    --backbone "${BACKBONE}" --dataset "${DATASET}" \
    ${MODE} "${EXTRA[@]}" "${EXTRA_GLOBAL[@]}" "$@" || status=1
done

# Per-task, because there is no safe moment for one task to aggregate the
# others: they finish in any order and a "last one writes the summary" rule is a
# race. Read the sweep with:
#   cat runs/analysis/<dataset>/array<jobid>/*/stats.txt
{
  echo "== ${BACKBONE}   dataset=${DATASET}   task=${TASK}   $(date -Is)"
  [ "${status}" = "0" ] || echo "   RUN FAILED -- see logs/segsweep-${SLURM_ARRAY_JOB_ID}_${TASK}.out"
  grep -E "^\[setup\] (segmenter|segment at)|segments,|uncovered patches|double-counted|range compression|shrinkage lam|score spread after|detected:" \
    "${REPO_ROOT}/logs/segsweep-${SLURM_ARRAY_JOB_ID}_${TASK}.out" 2>/dev/null
  echo
} > "${UNIMASK_ANALYSIS_DIR}/stats.txt"

echo
echo "############################################################"
cat "${UNIMASK_ANALYSIS_DIR}/stats.txt"
echo "read the whole sweep with:"
echo "  cat ${ROOT}/*/stats.txt"
exit "${status}"
