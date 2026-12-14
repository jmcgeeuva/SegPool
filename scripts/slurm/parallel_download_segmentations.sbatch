#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:1
# A lean request fits where a big one cannot: on a full cluster most idle GPUs
# sit on nodes whose CPUs or memory other jobs have taken. Measured on 2-GPU
# tasks of this script: 4.7 GB peak (cgroup MaxRSS) and ~2.4 busy CPUs for TWO
# workers, so one worker has ~3x headroom here.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# A task is ~1 h (2 chunks of 250 images at ~7 s each). The limit leaves ~2x
# margin, and a short limit is what lets these tasks backfill into gaps in the
# queue -- the whole reason for many small tasks over one long job.
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
#
# Precompute SAM2 label maps as an ARRAY of short 1-GPU tasks, one worker each.
#
# RUN IT WITH bash, NOT sbatch -- it submits itself:
#
#   bash scripts/slurm/parallel_download_segmentations.sbatch imagenet1k
#   TASKS=200 CONCURRENT=8 bash scripts/slurm/parallel_download_segmentations.sbatch imagenet1k
#
#   TASKS       array size (default 2600: at most 2 chunks per task on an empty
#               ImageNet cache). Any size is correct; it only sets how much work
#               each task gets. Keep it at <= 2 unfinished chunks per task, or a
#               task can outrun the 2 h limit.
#   CONCURRENT  tasks running at once (default 32 = the 32 GPU/user QOS limit)
#   NICE        Slurm --nice for the array (default 0). Between two of your own
#               jobs on one GPU type, the only priority term that differs is age,
#               worth at most 10000 here -- so NICE=10000 puts every other job of
#               yours ahead of these tasks.
#   GPU_KIND    standard (default): the gpu partition, env `bound`.
#               mig: 1g.24gb slices of the Blackwell MIG node (gpu-mig, 16 slices
#               per user), env `bound-blackwell`, 3 h limit (a slice is ~0.7x an A6000).
#
# HANDOFF -- give part of a QUEUED array to a new array, e.g. to MIG slices:
#
#   HANDOFF_FROM=<array job id> HANDOFF_TASKS=320-1023 GPU_KIND=mig CONCURRENT=16 \
#     bash scripts/slurm/parallel_download_segmentations.sbatch imagenet1k
#
# Cancels the source's tasks in that range that have not started, and submits
# exactly those task ids, under the source's slot scheme, as a new array. Works
# in either direction and can be repeated to rebalance. The verify job is made
# to wait for the new array as well.
#
# The same file plays three roles, picked by the environment:
#
#   submit   your shell     lock, check nothing is queued, --prepare, sbatch the
#                           array, sbatch a verify job to run after it
#   worker   array task     one worker per GPU, on this task's chunks
#   verify   CPU job        --verify over every chunk once the array is done
#
# RACE CONDITIONS -- HOW EACH ONE IS RULED OUT
#   meta.json     Written by exactly one process: `--prepare`, run by the submit
#                 role before the array exists. Workers only read it, and refuse
#                 to start if it is missing or differs.
#   temp files    `--prepare` deletes temp files left by killed writes. It runs
#                 only after the submit role has checked that NO job for this
#                 dataset is queued or running, so no live writer can own one.
#   chunks        Chunk i belongs to slot i mod (TASKS x GPUS_PER_TASK); the slots
#                 of one submission are disjoint, so every chunk has exactly one
#                 writer. Each write goes to a temp file named after its process
#                 and is renamed into place: a chunk is absent or complete, never torn.
#   slot maths    Every task must run exactly GPUS_PER_TASK workers, or slots would
#                 overlap. A task whose allocation differs exits unused.
#   handoff       Only tasks cancelled while still PENDING change arrays; a task
#                 that started is left out. The new array uses the source's TASKS
#                 and absolute task ids, so each moved slot still has one owner,
#                 and chunk ownership never depends on which array holds a task.
#                 It never runs --prepare: the source's workers may be writing.
#   two submits   Refused. The submit role holds a lock and checks the queue for
#                 any job named segcache-<dataset> -- this array's name and the
#                 4-GPU download_segmentations.sbatch's alike. That script in
#                 turn exits if it finds one of these tasks running.
#   bare sbatch   A worker not started by the submit role exits unused, since it
#                 would bypass all of the above.
#
# RESUMING. Finished chunks are skipped. If tasks time out or fail, run the same
# command again once the queue is clear; a smaller TASKS is fine for the rest.

# An array task runs a spooled COPY of this file, so only there does the repo
# come from SLURM_SUBMIT_DIR. Everywhere else the file's own location is used --
# a shell that is itself inside a Slurm job (an OOD VS Code session) carries
# that job's SLURM_SUBMIT_DIR, which is not this repo.
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
SCRIPT="${REPO_ROOT}/scripts/slurm/parallel_download_segmentations.sbatch"
PRECOMPUTE="${REPO_ROOT}/scripts/segmentation/precompute_segmentations.py"
GPUS_PER_TASK=1                  # must match the --gres line above

DATASET="${1:?usage: bash parallel_download_segmentations.sbatch <dataset> [extra args]}"
shift || true
EXTRA_ARGS=("$@")
NAME="segcache-${DATASET}"

source "${REPO_ROOT}/scripts/slurm/common.sh"
# common.sh sets -e; exit codes are handled explicitly below.
set +e

# Weights are staged locally; a compute node may have no outbound network.
export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_OFFLINE=1

# Last stdout line only: a library imported on the way may print its own.
count_remaining() {
  python "${PRECOMPUTE}" --dataset "${DATASET}" --remaining "${EXTRA_ARGS[@]}" | tail -n 1
}

# =========================================================================== #
# verify -- a CPU job that runs once the whole array has ended
# =========================================================================== #
if [[ "${SEGCACHE_ROLE:-}" == verify ]]; then
  left=$(count_remaining)
  echo "chunks missing  ${left}"
  python "${PRECOMPUTE}" --dataset "${DATASET}" --verify --verify-sample 2000 "${EXTRA_ARGS[@]}"
  status=$?
  if [[ "${left}" != 0 ]]; then
    echo "incomplete: ${left} chunks never written -- rerun the same submit command to fill them"
    status=1
  fi
  exit "${status}"
fi

# =========================================================================== #
# worker -- one array task
# =========================================================================== #
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if [[ "${SEGCACHE_ROLE:-}" != worker ]]; then
    echo "not started by the submit role -- run: bash ${SCRIPT} ${DATASET}"; exit 1
  fi
  # Task ids are absolute in [0, TASKS): a handoff array carries only a subset
  # of them, so neither its size nor its first index describes the slot scheme.
  TASK="${SLURM_ARRAY_TASK_ID}"
  if (( TASK < 0 || TASK >= SEGCACHE_TASKS )); then
    echo "task ${TASK} is outside 0..$(( SEGCACHE_TASKS - 1 )); exiting"; exit 1
  fi
  # Pin each worker to one ENTRY of the allocation, never to a bare index: the
  # allocated GPUs need not be numbered 0 and 1.
  IFS=, read -ra DEVICES <<< "${CUDA_VISIBLE_DEVICES:-}"
  if (( ${#DEVICES[@]} != GPUS_PER_TASK )); then
    echo "allocation has ${#DEVICES[@]} GPUs, the slot maths needs exactly ${GPUS_PER_TASK}; exiting"
    exit 1
  fi
  echo "task ${TASK} of ${SEGCACHE_TASKS}   gpus ${DEVICES[*]}"

  pids=()
  for w in "${!DEVICES[@]}"; do
    CUDA_VISIBLE_DEVICES="${DEVICES[$w]}" python "${PRECOMPUTE}" --dataset "${DATASET}" \
      --task "${TASK}" --num-tasks "${SEGCACHE_TASKS}" \
      --worker "${w}" --num-workers "${GPUS_PER_TASK}" "${EXTRA_ARGS[@]}" \
      > >(sed -u "s/^/[w${w}] /") 2>&1 &      # -u: sed block-buffers into a file otherwise
    pids+=($!)
  done
  # Wait on each pid, so one failed worker is reported rather than masked by a
  # bare `wait` returning success.
  status=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
  done
  echo "task ${TASK} finished, status ${status}"
  exit "${status}"
fi

# =========================================================================== #
# submit -- your shell
# =========================================================================== #
TASKS="${TASKS:-2600}"
CONCURRENT="${CONCURRENT:-32}"
NICE="${NICE:-0}"
GPU_KIND="${GPU_KIND:-standard}"
mkdir -p "${REPO_ROOT}/logs"

# Where the tasks run, and the environment that can run there. The MIG slices
# are Blackwell (sm_120), which the torch 2.5.1 in `bound` has no kernels for.
# Measured on 30 cached images (segcache_env_check.py): bound-blackwell on a
# slice agrees with the cache on 99.70% of pixels (worst image 96.9%), against
# 99.99% for bound on another GPU; 10.0 s/img, ~0.7x an A6000.
case "${GPU_KIND}" in
  standard) KIND_FLAGS=(); KIND_ENV=",CONDA_ENV=bound" ;;
  mig)      KIND_FLAGS=(--partition=gpu-mig --constraint=mig --gres=gpu:1g.24gb:1 --time=03:00:00)
            KIND_ENV=",CONDA_ENV=bound-blackwell" ;;
  *)        echo "GPU_KIND must be standard or mig, got '${GPU_KIND}'"; exit 1 ;;
esac

# Two submit commands at once would both pass the queue check below before
# either had queued anything. The lock serialises them.
exec 9> "${REPO_ROOT}/logs/.${NAME}.submit.lock"
if ! flock -n 9; then
  echo "another submit for ${DATASET} is in progress; not submitting"; exit 1
fi

# --------------------------------------------------------------------------- #
# handoff -- move not-yet-started tasks of a queued array to a new array
# --------------------------------------------------------------------------- #
if [[ -n "${HANDOFF_FROM:-}" ]]; then
  RANGE="${HANDOFF_TASKS:?set HANDOFF_TASKS=<lo>-<hi>, the task ids to move}"
  if ! [[ "${RANGE}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    echo "HANDOFF_TASKS must look like 320-1023, got '${RANGE}'"; exit 1
  fi
  lo="${BASH_REMATCH[1]}"; hi="${BASH_REMATCH[2]}"
  if ! squeue --noheader --user="${USER}" --name="${NAME}" --format=%F | grep -qx "${HANDOFF_FROM}"; then
    echo "${HANDOFF_FROM} is not a queued ${NAME} array; not handing off"; exit 1
  fi
  # The source's slot scheme: the new array must deal chunks exactly as it does.
  tasks=$(sacct -j "${HANDOFF_FROM}" -X -n -P -o SubmitLine | grep -o 'SEGCACHE_TASKS=[0-9]*' \
          | head -n 1 | cut -d= -f2)
  if ! [[ "${tasks}" =~ ^[0-9]+$ ]] || (( lo > hi || hi >= tasks )); then
    echo "could not read the source's TASKS ('${tasks}'), or ${RANGE} is outside it"; exit 1
  fi

  # Cancel only tasks that have NOT started. A task that has started keeps its
  # slot and is left out below, so no chunk is ever reachable from two arrays.
  scancel --state=PENDING "${HANDOFF_FROM}_[${lo}-${hi}]"
  while squeue --noheader -r -j "${HANDOFF_FROM}" -t PENDING --format=%K \
        | awk -v lo="${lo}" -v hi="${hi}" '$1 >= lo && $1 <= hi {f = 1} END {exit !f}'; do
    sleep 2
  done
  # Started = still in the queue (running) or recorded with a real start time.
  started=$( { squeue --noheader -r -j "${HANDOFF_FROM}" --format=%K
               sacct -j "${HANDOFF_FROM}" -X -n -P -o JobID,Start \
                 | awk -F'|' '$2 ~ /^[0-9]/ {sub(/.*_/, "", $1); print $1}'; } \
             | grep -xE '[0-9]+' | sort -un)
  spec=$(printf '%s\n' "${started}" | python -c '
import sys
lo, hi = int(sys.argv[1]), int(sys.argv[2])
skip = {int(x) for x in sys.stdin.read().split()}
ids = [i for i in range(lo, hi + 1) if i not in skip]
runs, i = [], 0
while i < len(ids):
    j = i
    while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
        j += 1
    runs.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
    i = j + 1
print(",".join(runs))' "${lo}" "${hi}")
  if [[ -z "${spec}" ]]; then
    echo "every task in ${RANGE} had already started; nothing to hand off"; exit 0
  fi
  array=$(sbatch --parsable --job-name="${NAME}" --array="${spec}%${CONCURRENT}" \
                 --nice="${NICE}" "${KIND_FLAGS[@]}" --chdir="${REPO_ROOT}" \
                 --export=ALL,SEGCACHE_ROLE=worker,SEGCACHE_TASKS="${tasks}${KIND_ENV}" \
                 "${SCRIPT}" "${DATASET}" "${EXTRA_ARGS[@]}")
  if [[ -z "${array}" ]]; then
    echo "sbatch failed AFTER tasks ${spec} of ${HANDOFF_FROM} were cancelled: their chunks"
    echo "are unowned. Resubmit them with this same command once the cause is fixed."
    exit 1
  fi
  echo "handoff ${HANDOFF_FROM} tasks ${spec} -> array ${array} (${GPU_KIND}, ${tasks}-slot scheme, nice ${NICE})"
  # The verify job must wait for the new array too, or it would run while the
  # new array is still writing and list its live temp files as crash debris.
  for verify in $(squeue --noheader --user="${USER}" --name="${NAME}-verify" --format=%i); do
    have=$(squeue --noheader -j "${verify}" --format=%E | grep -oE 'afterany:[0-9]+' \
           | cut -d: -f2 | paste -sd:)
    scontrol update JobId="${verify}" Dependency="afterany:${have:+${have}:}${array}" \
      && echo "verify  ${verify} now waits for ${have:+${have} and }${array}"
  done
  exit 0
fi

# A leftover verify job counts too: it would run as soon as its old array ended
# and report on a cache the new array is still filling.
queued=$(squeue --noheader --user="${USER}" --name="${NAME},${NAME}-verify" --format="%i %j %T")
if [[ -n "${queued}" ]]; then
  echo "jobs for ${DATASET} are already queued or running -- not submitting:"
  echo "${queued}"
  echo "wait for them to end, or scancel -n ${NAME}, then rerun this command"
  exit 1
fi

# The single writer of meta.json, and the only cleaner of orphan temp files --
# safe now because the check above found no job that could own one.
python "${PRECOMPUTE}" --dataset "${DATASET}" --prepare "${EXTRA_ARGS[@]}" || exit 1
todo=$(count_remaining)
if ! [[ "${todo}" =~ ^[0-9]+$ ]]; then
  echo "could not count remaining chunks (got '${todo}')"; exit 1
fi
echo "chunks to do  ${todo}"
if (( todo == 0 )); then
  echo "nothing to do -- the cache is complete. Check it with:"
  echo "  python ${PRECOMPUTE} --dataset ${DATASET} --verify"
  exit 0
fi

array=$(sbatch --parsable --job-name="${NAME}" --array="0-$(( TASKS - 1 ))%${CONCURRENT}" \
               --nice="${NICE}" "${KIND_FLAGS[@]}" --chdir="${REPO_ROOT}" \
               --export=ALL,SEGCACHE_ROLE=worker,SEGCACHE_TASKS="${TASKS}${KIND_ENV}" \
               "${SCRIPT}" "${DATASET}" "${EXTRA_ARGS[@]}") || exit 1
echo "array   ${array}   ${NAME}   ${TASKS} tasks, ${CONCURRENT} at a time, ${GPUS_PER_TASK} GPU each (${GPU_KIND}), nice ${NICE}"

# --wrap, not the script file: the file's #SBATCH lines would ask for GPUs and
# an array, and command-line flags cannot take those away. Verification only
# reads files, so it runs on a CPU node.
printf -v cmd '%q ' bash "${SCRIPT}" "${DATASET}" "${EXTRA_ARGS[@]}"
check=$(sbatch --parsable --job-name="${NAME}-verify" --account=eng_viva --partition=standard \
               --cpus-per-task=4 --mem=32G --time=04:00:00 \
               --dependency=afterany:"${array}" \
               --output="${REPO_ROOT}/logs/%x-%j.out" \
               --export=ALL,SEGCACHE_ROLE=verify \
               --chdir="${REPO_ROOT}" --wrap="${cmd}") || exit 1
echo "verify  ${check}   ${NAME}-verify   runs after every array task has ended"
