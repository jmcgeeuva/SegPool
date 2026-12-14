#!/bin/bash
# Submit the full smoke matrix: every mask source plus the two deliberate
# failure configurations, 1 GPU and ~30s each.
#
# The two failures are the point. They are what shows the collapse detector
# works, and re-running this after any change to the masking code is the cheapest
# way to find out whether the guarantees still hold.
#
#   bash scripts/slurm/smoke_matrix.sh          # submit
#   bash scripts/slurm/smoke_matrix.sh report   # print the table once they finish
set -euo pipefail
cd "$(dirname "$0")/../.."

report() {
  printf "%-20s %8s  %6s  %6s  %5s  %7s  %6s  %7s  %6s  %s\n" \
    run loss ratio soft tgt snr spread entropy iou flag
  for d in runs/smoke/*/; do
    python - "$d" <<'PY'
import json, os, sys, math
d = sys.argv[1]; n = os.path.basename(d.rstrip('/'))
try:
    m = json.load(open(d + 'summary.json'))['final']
except Exception:
    print(f"{n:20s} NO SUMMARY"); raise SystemExit
flag = 'FLAGGED' if os.path.exists(d + 'FLAGGED') else ''
print(f"{n:20s} {m.get('train/loss',0):8.4f}  {m.get('mask/realized_ratio',0):.4f}  "
      f"{m.get('mask/soft_ratio',0):.4f}  {m.get('mask/ratio_target',0):.2f}  "
      f"{m.get('mask/policy_snr',-1):+7.3f}  {m.get('mask/score_spread',0):6.3f}  "
      f"{m.get('mask/frequency_entropy',0):7.4f}  "
      f"{m.get('mask/epoch_overlap_iou',math.nan):6.3f}  {flag}")
PY
  done
}

if [[ "${1:-}" == "report" ]]; then report; exit 0; fi

rm -rf runs/smoke
for src in unet mlp self_attn random block grid hpm attmask_high attmask_hint \
           static_learned random_param_matched; do
  sbatch -Q scripts/slurm/smoke.sbatch "${src}"
done

# Deliberate failures. Both MUST come back FLAGGED.
TAG=unet_penalty_soft sbatch -Q scripts/slurm/smoke.sbatch unet \
  --set mask.kwargs.enforcement=penalty --set mask.kwargs.mask_mode=soft
TAG=unet_gumbel_tau1 sbatch -Q scripts/slurm/smoke.sbatch unet \
  --set mask.kwargs.gumbel=true --set mask.kwargs.tau=1.0

# The predecessor's curriculum, on a shared ratio ramp.
TAG=unet_curriculum sbatch -Q scripts/slurm/smoke.sbatch unet \
  --set mask.learned_fraction_schedule.start=0.0 \
  --set mask.learned_fraction_schedule.final=0.5 \
  --set mask.learned_fraction_schedule.warmup_epochs=1 \
  --set mask.ratio_schedule.start=0.9 --set mask.ratio_schedule.final=0.5

echo "submitted. when the queue drains:  bash scripts/slurm/smoke_matrix.sh report"
