#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# A task is ~1 h (500-750 images per GPU at ~5 s each). The limit leaves ~2x
# margin, and a short limit is what lets these tasks backfill into gaps in the
# queue -- the whole reason for many small tasks over one long job.
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
#
# Precompute SAM2 label maps as an ARRAY of short 2-GPU tasks, one worker per GPU.
#
# RUN IT WITH bash, NOT sbatch -- it submits itself:
#
#   bash scripts/slurm/parallel_download_segmentations.sbatch imagenet1k
#   TASKS=200 CONCURRENT=8 bash scripts/slurm/parallel_download_segmentations.sbatch imagenet1k
#
#   TASKS       array size (default 1000). Any size is correct; it only sets how
#               much work each task gets.
#   CONCURRENT  tasks running at once (default 16 = the 32 GPU/user QOS limit)
#
# The same file plays three roles, picked by the environment:
#
#   submit   your shell     lock, check nothing is queued, --prepare, sbatch the
#                           array, sbatch a verify job to run after it
#   worker   array task     2 workers, one per GPU, on this task's chunks
#   verify   CPU job        --verify over every chunk once the array is done
#
# RACE CONDITIONS -- HOW EACH ONE IS RULED OUT
#   meta.json     Written by exactly one process: `--prepare`, run by the submit
#                 role before the array exists. Workers only read it, and refuse
#                 to start if it is missing or differs.
#   temp files    `--prepare` deletes temp files left by killed writes. It runs
#                 only after the submit role has checked that NO job for this
#                 dataset is queued or running, so no live writer can own one.
#   chunks        Chunk i belongs to slot i mod (TASKS x 2); the slots of one
#                 submission are disjoint, so every chunk has exactly one writer.
#                 Each write goes to a temp file named after its process and is
#                 renamed into place: a chunk is absent or complete, never torn.
#   slot maths    Every task must run exactly 2 workers, or slots would overlap.
#                 A task whose allocation is not exactly 2 GPUs exits unused.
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
PRECOMPUTE="${REPO_ROOT}/scripts/precompute_segmentations.py"
GPUS_PER_TASK=2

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
  TASK=$(( SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN ))
  if [[ "${SLURM_ARRAY_TASK_COUNT}" != "${SEGCACHE_TASKS}" ]]; then
    echo "array has ${SLURM_ARRAY_TASK_COUNT} tasks, submitted for ${SEGCACHE_TASKS}; exiting"; exit 1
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
TASKS="${TASKS:-1000}"
CONCURRENT="${CONCURRENT:-16}"
mkdir -p "${REPO_ROOT}/logs"

# Two submit commands at once would both pass the queue check below before
# either had queued anything. The lock serialises them.
exec 9> "${REPO_ROOT}/logs/.${NAME}.submit.lock"
if ! flock -n 9; then
  echo "another submit for ${DATASET} is in progress; not submitting"; exit 1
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
               --chdir="${REPO_ROOT}" \
               --export=ALL,SEGCACHE_ROLE=worker,SEGCACHE_TASKS="${TASKS}" \
               "${SCRIPT}" "${DATASET}" "${EXTRA_ARGS[@]}") || exit 1
echo "array   ${array}   ${NAME}   ${TASKS} tasks, ${CONCURRENT} at a time, ${GPUS_PER_TASK} GPUs each"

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
