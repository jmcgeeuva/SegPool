#!/bin/bash
#SBATCH --job-name=unimask-ft
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
# Same architecture pin as eval.sbatch: torch 2.5.1+cu124 has no kernels for
# Blackwell. V100 is left out too: fine-tuning autocasts to bf16.
#SBATCH --constraint=a100|a6000|a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
# ViT-B at 224, 50 epochs of a 50k-image dataset: ~1.5 h on an A100, several on
# an A40. There is no resume, so the limit leaves wide margin.
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
#   sbatch --export=ALL scripts/slurm/finetune.sbatch <config> <checkpoint> <out_dir> <dataset> [extra --set]
#
# ONE DATASET PER JOB. `main.py finetune` loads the encoder once and fine-tunes
# it in place for each entry of finetune.datasets in turn, so a second dataset
# in the same process would start from the first one's fine-tuned weights, not
# the pretrained checkpoint. The <dataset> argument replaces the list with that
# single entry, keeping the recipe from the config (epochs, batch_size, lr).
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPO_ROOT}/scripts/slurm/common.sh"

CONFIG="${1:?usage: finetune.sbatch <config> <checkpoint> <out_dir> <dataset> [extra]}"
CKPT="${2:?missing checkpoint}"
OUT="${3:?missing out dir}"
DATASET="${4:?missing dataset}"
shift 4 || true

ENTRY=$(python - "${CONFIG}" "${DATASET}" <<'PY'
import sys, json
from main import load_config
cfg, name = load_config(sys.argv[1]), sys.argv[2]
match = [d for d in cfg.get("finetune", {}).get("datasets", []) if d["name"] == name]
if len(match) != 1:
    sys.exit(f"{name!r} is not exactly one entry of finetune.datasets in {sys.argv[1]}")
print(json.dumps(match))
PY
) || exit 1
echo "finetune    ${ENTRY}"

launch 1 main.py finetune --config "${CONFIG}" --checkpoint "${CKPT}" --out-dir "${OUT}" \
  --set "finetune.datasets=${ENTRY}" "$@"
