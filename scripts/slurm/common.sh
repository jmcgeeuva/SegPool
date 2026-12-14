# Sourced by every job and launcher. Run or submit them from the repository root.
[[ -f main_pretrain.py ]] || { echo "run this from the repository root" >&2; exit 1; }
source paths.sh
mkdir -p logs
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

need_python() {  # need_python PRETRAIN_PYTHON|EVAL_PYTHON
  [[ -x "${!1:-}" ]] || { echo "$1 not found: create the conda environments or set $1 (see paths.sh)" >&2; exit 1; }
}
submit() {       # sbatch; prints the job id
  local id
  id=$(sbatch --parsable "$@") || return 1
  after_submit "${id}" >&2
  echo "${id}"
}
gpu_count() { nvidia-smi -L | wc -l; }
free_port() { echo $(( 20000 + ${SLURM_JOB_ID:-RANDOM} % 20000 )); }
