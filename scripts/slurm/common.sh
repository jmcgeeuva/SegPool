#!/bin/bash
# Sourced by every sbatch script. Sets up the environment and the log path.
#
# Kept separate so that a change to the conda environment or the distributed
# launch is made in one place rather than in each sbatch template, where the
# copies would drift and two arms of an experiment would run under different
# settings.

set -eo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CONDA_ENV="${CONDA_ENV:-bound}"

# `set -u` is deliberately NOT enabled across this block: the system /etc/bashrc
# reads PS1 unconditionally, which aborts a non-interactive shell under -u, and
# conda's own activation scripts are not -u clean either.
#
# `conda activate` does not work in a batch shell without the shell hook -- conda
# is a binary on PATH, not a shell function, and activating gives
# "Run 'conda init' before 'conda activate'". Install the hook explicitly rather
# than relying on an interactive rc file having done it.
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)" 2>/dev/null || true
fi
if ! conda activate "${CONDA_ENV}" 2>/dev/null; then
  # Fall back to the env's bin directory. Enough for a self-contained pytorch
  # env and independent of conda's shell integration entirely.
  CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${HOME}/.conda/envs/${CONDA_ENV}}"
  if [[ ! -x "${CONDA_ENV_PREFIX}/bin/python" ]]; then
    echo "cannot find conda env '${CONDA_ENV}' (tried activate and ${CONDA_ENV_PREFIX})" >&2
    exit 1
  fi
  export PATH="${CONDA_ENV_PREFIX}/bin:${PATH}"
  echo "conda activate failed; using ${CONDA_ENV_PREFIX}/bin directly"
fi
set -u

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export UNIMASK_DATA_ROOT="${UNIMASK_DATA_ROOT:-/standard/eng_vivastorage/unimodal_masking/datasets}"
# Compute nodes may have no outbound network; W&B buffers to disk and is synced
# afterwards with `wandb sync`.
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${REPO_ROOT}/wandb}"
# Threads are per-rank; without this each rank grabs every core and they thrash.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

cd "${REPO_ROOT}"

echo "host        $(hostname)"
echo "job         ${SLURM_JOB_ID:-none} ${SLURM_ARRAY_TASK_ID:+(task ${SLURM_ARRAY_TASK_ID})}"
echo "gpus        ${SLURM_GPUS_ON_NODE:-?}  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | tr '\n' ' ' || echo none)"
echo "env         ${CONDA_ENV}  python $(python -V 2>&1)"
echo "data root   ${UNIMASK_DATA_ROOT}"

launch() {
  # Single process for one GPU, torchrun for more. torchrun on one GPU works but
  # adds a rendezvous that fails confusingly on a node with no free port.
  local ngpu="$1"; shift
  if [[ "${ngpu}" -le 1 ]]; then
    python "$@"
  else
    local port=$((20000 + (${SLURM_JOB_ID:-$RANDOM} % 20000)))
    torchrun --nproc_per_node="${ngpu}" --master_addr=127.0.0.1 --master_port="${port}" "$@"
  fi
}
