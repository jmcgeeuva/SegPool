# Activates the first conda environment that supports the GPU this job landed on. Source it from a batch script:
#   source scripts/pick-env.sh main main-cu128        # preferred environment first
# What each environment supports comes from ~/.config/slurm-kit/env-facts.tsv (written by slurm_env_audit); one that
# isn't listed there is checked with its own PyTorch. If none supports the GPU, the job stops here with a message.
# Works under `set -euo pipefail`. The older form still works: "10.0:env" means env when compute capability >= 10.0.

_rk_activate() {  # conda's own scripts use unset variables, so nounset is off while they run
  case $- in *u*) set +u; _rk_u=1 ;; *) _rk_u=0 ;; esac
  if [ "$(type -t conda 2>/dev/null)" != function ] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook 2>/dev/null)" || true
  fi
  _rk_rc=0; conda activate "$1" || _rk_rc=$?
  if [ "$_rk_u" = 1 ]; then set -u; fi
  return "$_rk_rc"
}

# state of one environment on every GPU of the job: args "caps" "architectures" "results of real jobs"
_rk_state() {
  awk -v caps="$1" -v arches="$2" -v runs="$3" 'BEGIN {
    n = split(caps, C, " "); m = split(arches, A, " "); r = split(runs, R, " "); worst = 3
    split("no unknown inferred verified", name, " ")
    for (i = 1; i <= n; i++) {
      split(C[i], c, "."); st = -1; sm = 0; ptx = 0; hit = 0
      for (j = 1; j <= r; j++) { split(R[j], e, "="); if (e[1] == C[i]) st = (e[2] == "ok") ? 3 : 0 }
      for (j = 1; j <= m; j++) {
        exact = (A[j] ~ /a$/); v = A[j]; sub(/^[a-z]+_/, "", v); sub(/a$/, "", v)
        maj = int(v / 10); mnr = v % 10
        if (A[j] ~ /^sm_[0-9]+a?$/) { sm = 1; if (maj == c[1] && (exact ? mnr == c[2] : mnr <= c[2] + 0)) hit = 1 }
        else if (A[j] ~ /^compute_[0-9]+$/ && v + 0 <= c[1] * 10 + c[2]) ptx = 1
      }
      if (st < 0) st = !sm ? 1 : hit ? 2 : ptx ? 1 : 0
      if (st < worst) worst = st
    }
    print name[worst + 1] }'
}

_rk_live() {  # architectures of an environment that has no entry in the facts file
  ( _rk_activate "$1" >/dev/null 2>&1 && python -c 'import torch; print(torch._C._cuda_getArchFlags() or "")' 2>/dev/null ) || true
}

_rk_stop() {
  echo "pick-env: $1" >&2
  if [ -n "${SLURM_JOB_ID:-}" ]; then exit 1; fi
}

_rk_main() {
  local facts="${SLURM_KIT_ENV_FACTS:-$HOME/.config/slurm-kit/env-facts.tsv}"
  local gpus caps gpu sms env="" why="" old=0 a e line arches runs st maybe="" seen="" dir cap
  gpus=$(nvidia-smi --query-gpu=compute_cap,name --format=csv,noheader 2>/dev/null | grep -E '^[0-9]+\.[0-9]+ *,' || true)
  caps=$(printf '%s\n' "$gpus" | cut -d, -f1 | tr -d ' ' | sort -u | tr '\n' ' ' | sed 's/ *$//')
  gpu=$(printf '%s\n' "$gpus" | head -n 1 | cut -d, -f2- | sed 's/^ *//')
  sms=$(printf '%s' "$caps" | sed -e 's/\.//g' -e 's/\([0-9][0-9]*\)/sm_\1/g')
  for a in "$@"; do
    if printf '%s' "$a" | grep -Eq '^[0-9]+(\.[0-9]+)?:'; then old=1; fi
  done

  if [ "$old" = 1 ]; then
    cap=${caps%% *}
    for a in "$@"; do
      case "$a" in
        *:*) if [ -z "$env" ] && [ -n "$cap" ] && awk -v a="$cap" -v b="${a%%:*}" 'BEGIN{exit !(a+0 >= b+0)}'; then env=${a#*:}; fi ;;
        *) if [ -z "$env" ]; then env=$a; fi ;;
      esac
    done
    why="rule"
  elif [ -z "$caps" ]; then
    env=${1:-}; why="no GPU found"
  else
    for e in "$@"; do
      line=""
      if [ -r "$facts" ]; then line=$(awk -F '\t' -v e="$e" '$1 == e { print; exit }' "$facts"); fi
      arches=$(printf '%s' "$line" | cut -f2); runs=$(printf '%s' "$line" | cut -f3)
      if [ -z "$line" ] || { [ "$arches" = "-" ] && [ "$runs" = "-" ]; }; then arches=$(_rk_live "$e"); runs=""; fi
      st=$(_rk_state "$caps" "$arches" "$runs")
      seen="$seen $e=$st"
      case "$st" in
        verified|inferred) env=$e; why=$st; break ;;
        unknown) if [ -z "$maybe" ]; then maybe=$e; fi ;;
      esac
    done
    if [ -z "$env" ] && [ -n "$maybe" ]; then env=$maybe; why="support unknown"; fi
  fi

  if [ -z "$env" ]; then
    _rk_stop "no environment supports this GPU: ${gpu:-unknown} ($sms); tried:${seen:- none given}. Pair or build one (slurm-gpu-envs skill)."
    return 1
  fi
  echo "pick-env: GPU ${gpu:-none} (${sms:-no GPU}) -> conda env $env [$why] at $(date +%s)"
  if ! _rk_activate "$env"; then
    _rk_stop "could not activate conda env $env (is conda set up before this line?)"
    return 1
  fi
  # a small record, so that slurm-kit can mark this pair as verified once the job completes
  if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "$caps" ]; then
    dir="$HOME/.config/slurm-kit/env-runs"
    for cap in $caps; do
      a="$dir/$(printf '%s' "$env" | tr '/' '_')__$cap"
      { mkdir -p "$dir" && printf '%s|%s|%s|%s|%s\n' "$(date +%s)" "$SLURM_JOB_ID" "$env" "$cap" "$gpu" > "$a.$$" && mv -f "$a.$$" "$a"; } 2>/dev/null || true
    done
  fi
}

_rk_main "$@"
unset -f _rk_activate _rk_state _rk_live _rk_stop _rk_main
unset _rk_u _rk_rc
