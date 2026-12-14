# Storage locations and Python interpreters. Use:  source paths.sh   (from the repository root)
#
# Set your own values in the environment or in paths.local.sh (not tracked by git), for example:
#   export SEGPOOL_DATA=/data/segpool/datasets
#   export SBATCH_ACCOUNT=my-allocation SBATCH_PARTITION=gpu      # read by sbatch itself
SEGPOOL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "${SEGPOOL_ROOT}/paths.local.sh" ]] && source "${SEGPOOL_ROOT}/paths.local.sh"

export SEGPOOL_DATA="${SEGPOOL_DATA:-${SEGPOOL_ROOT}/storage/datasets}"       # STL-10, CIFAR, Flowers-102
export SEGPOOL_REGIONS="${SEGPOOL_REGIONS:-${SEGPOOL_ROOT}/storage/regions}"  # SAM 2 / SLIC region maps
export SEGPOOL_RUNS="${SEGPOOL_RUNS:-${SEGPOOL_ROOT}/runs}"                   # checkpoints and results

# Python of the two conda environments (environments/*.yml), looked up by name unless set.
_env_python() { conda env list 2>/dev/null | awk -v n="$1" '$1 == n { print $NF "/bin/python" }'; }
export PRETRAIN_PYTHON="${PRETRAIN_PYTHON:-$(_env_python segpool-pretrain)}"
export EVAL_PYTHON="${EVAL_PYTHON:-$(_env_python segpool-eval)}"

# Called with each submitted job id; redefine it in paths.local.sh if your cluster needs a follow-up.
declare -F after_submit >/dev/null || after_submit() { :; }
