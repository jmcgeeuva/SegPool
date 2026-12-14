#!/bin/bash
#SBATCH --job-name=segcache
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no SASS for
# Blackwell and dies after the job is already scheduled.
#SBATCH --constraint=a100|a6000|a40|v100
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
# The partition's maximum. ImageNet-1k needs ~20 days on 4 GPUs, so it runs as
# a CHAIN of these jobs -- see "continuing" below.
#SBATCH --time=3-00:00:00
# 30 minutes before the time limit, signal THIS shell (B:) with USR1, which is
# what queues the next job in the chain. scancel sends TERM, not USR1, so
# cancelling a job never queues a successor.
#SBATCH --signal=B:USR1@1800
# Slurm itself refuses to start a job while another of the same name and user
# is running -- two submissions for one dataset queue behind each other.
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Precompute SAM2 segmentation label maps for one dataset: ONE job, 4 GPUs, one
# worker process per GPU.
#
#   sbatch --job-name=segcache-stl10      scripts/slurm/download_segmentations.sbatch stl10
#   sbatch --job-name=segcache-imagenet1k scripts/slurm/download_segmentations.sbatch imagenet1k
#
# --job-name matters: it is how a job recognises another one for the same
# dataset, and how the chain names its successor.
#
# NO RACE CONDITIONS, BY CONSTRUCTION
#   * One job per dataset at a time: --dependency=singleton, and as a second
#     guard a job that finds another RUNNING job with its name exits at once,
#     before touching anything.
#   * meta.json is written by a single `--prepare` call, here, before any worker
#     starts. Workers never write it.
#   * Each chunk has exactly one worker. Writes go to a temp file named after the
#     writing process and are renamed into place -- a chunk is either absent or
#     complete.
#
# CONTINUING PAST THE 3-DAY LIMIT
#   On USR1 the job queues a copy of itself that starts only after this one ends
#   (--dependency=afterany). The copy skips every chunk already on disk and
#   carries on. The chain stops when nothing is left to do, and is capped at
#   MAX_CONTINUATIONS jobs as a guard against a job that makes no progress.
#
# STOPPING
#   scancel the running job. If it is between jobs, `squeue -n segcache-<dataset>`
#   shows the pending successor; scancel that too.

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"
# common.sh sets -e. This script manages child exit codes itself, and a `wait`
# interrupted by the USR1 trap returns non-zero -- under -e that would kill the
# job at exactly the moment it is meant to queue its successor.
set +e

DATASET="${1:?usage: download_segmentations.sbatch <dataset> [extra args]}"
shift || true
EXTRA_ARGS=("$@")
MAX_CONTINUATIONS="${MAX_CONTINUATIONS:-15}"
CONTINUATION="${SEGCACHE_CONTINUATION:-0}"
PRECOMPUTE="${REPO_ROOT}/scripts/segmentation/precompute_segmentations.py"

# Weights are staged locally; a compute node may have no outbound network.
export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_OFFLINE=1

echo "dataset       ${DATASET}"
echo "job           ${SLURM_JOB_NAME} ${SLURM_JOB_ID}   continuation ${CONTINUATION}/${MAX_CONTINUATIONS}"

# --- one job per dataset -----------------------------------------------------
others=$(squeue --noheader --name="${SLURM_JOB_NAME}" --states=RUNNING --format=%i \
           | grep -v "^${SLURM_JOB_ID}$")
if [ -n "${others}" ]; then
  echo "another ${SLURM_JOB_NAME} job is already running (${others}); exiting untouched"
  exit 0
fi

# --- single writer for meta.json ---------------------------------------------
python "${PRECOMPUTE}" --dataset "${DATASET}" --prepare "${EXTRA_ARGS[@]}" || exit 1

# Last stdout line only: a library imported on the way may print its own.
count_remaining() {
  python "${PRECOMPUTE}" --dataset "${DATASET}" --remaining "${EXTRA_ARGS[@]}" | tail -n 1
}
todo=$(count_remaining)
if ! [[ "${todo}" =~ ^[0-9]+$ ]]; then
  echo "could not count remaining chunks (got '${todo}')"; exit 1
fi
echo "chunks to do  ${todo}"

# --- the chain ---------------------------------------------------------------
queue_successor() {
  if (( CONTINUATION >= MAX_CONTINUATIONS )); then
    echo "[chain] continuation cap ${MAX_CONTINUATIONS} reached -- not queueing another job"
    return
  fi
  next=$(sbatch --parsable --job-name="${SLURM_JOB_NAME}" \
                --dependency=afterany:"${SLURM_JOB_ID}",singleton \
                --export=ALL,SEGCACHE_CONTINUATION=$(( CONTINUATION + 1 )) \
                "${REPO_ROOT}/scripts/slurm/download_segmentations.sbatch" \
                "${DATASET}" "${EXTRA_ARGS[@]}")
  echo "[chain] time limit near -- queued ${next} to continue after this job"
}
trap queue_successor USR1

# --- one worker per GPU ------------------------------------------------------
# Pin each worker to one ENTRY of the allocation, never to a bare index: the
# allocated GPUs need not be numbered 0..3.
IFS=, read -ra DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0}"
WORKERS=${#DEVICES[@]}
echo "workers       ${WORKERS} (gpus ${DEVICES[*]})"

pids=()
if (( todo > 0 )); then
  for w in "${!DEVICES[@]}"; do
    CUDA_VISIBLE_DEVICES="${DEVICES[$w]}" python "${PRECOMPUTE}" --dataset "${DATASET}" \
      --task 0 --num-tasks 1 --worker "${w}" --num-workers "${WORKERS}" "${EXTRA_ARGS[@]}" \
      > >(sed -u "s/^/[w${w}] /") 2>&1 &      # -u: sed block-buffers into a file otherwise
    pids+=($!)
  done
fi

# `wait` returns early when the trapped USR1 arrives; keep waiting on a worker
# for as long as it is alive, and only then take its exit code.
status=0
for pid in "${pids[@]}"; do
  while true; do
    wait "${pid}"; rc=$?
    kill -0 "${pid}" 2>/dev/null && continue
    (( rc != 0 )) && status=1
    break
  done
done

# --- reached only when the work finished inside the time limit --------------
left=$(count_remaining)
if [[ "${left}" == 0 ]]; then
  echo "all chunks written -- verifying every chunk and 2000 sampled images"
  python "${PRECOMPUTE}" --dataset "${DATASET}" --verify --verify-sample 2000 "${EXTRA_ARGS[@]}"
  status=$?
else
  # Workers exited with work left and no time-out: a crash. Not resubmitted --
  # a job that crashes would crash again, and the cap exists for exactly that.
  echo "${left} chunks still missing after the workers exited -- see the [w*] lines above"
  status=1
fi
echo "done, status ${status}"
exit "${status}"
