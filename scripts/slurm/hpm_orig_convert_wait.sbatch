#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Wait for an original-HPM-code checkpoint, then convert it to our format.
#
#   sbatch -J convert-<arm>orig-e0NNN scripts/slurm/hpm_orig_convert_wait.sbatch <arm> <epoch>
#
# <arm> is hpm, mae or segpool; <epoch> is the 0-indexed epoch of a permanent
# checkpoint (*_0199.pth etc.). Their main_pretrain.py saves the checkpoint BEFORE
# it appends that epoch's line to the log, so a log line for <epoch> means the
# file is complete -- the .pth appearing on disk does not (torch.save is not
# atomic). Writes <run>/converted_epoch<NNNN>.pt; queue the eval afterok on this.
# Optional 3rd arg: the run directory name under external/hpm_orig (default
# <arm>500_stl10_s0), for seeds and variants such as segpool500_lam0_stl10_s0.
ARM="${1:?arm}"; EPOCH="${2:?epoch}"; RUN_NAME="${3:-${ARM}500_stl10_s0}"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
RUN="/scratch/${USER}/unimask_runs/external/hpm_orig/${RUN_NAME}"
# The checkpoint prefix is read off the run's one *_log.txt, so any dataset / epoch
# count works (stl10 ep500, imagenet1k ep200, ...).
LOGS=( "${RUN}"/*_log.txt )
[[ ${#LOGS[@]} == 1 && -f "${LOGS[0]}" ]] || { echo "expected exactly one *_log.txt in ${RUN}"; exit 1; }
PREFIX="${LOGS[0]%_log.txt}"
SRC="$(printf '%s_%04d.pth' "${PREFIX}" "${EPOCH}")"
DST="$(printf '%s/converted_epoch%04d.pt' "${RUN}" "${EPOCH}")"
LOG="${PREFIX}_log.txt"

logged() {
  [[ -f "${LOG}" ]] && python3 -c "
import json, sys
eps = [json.loads(l)['epoch'] for l in open('${LOG}') if l.strip()]
sys.exit(0 if eps and max(eps) >= ${EPOCH} else 1)"
}
echo "waiting for ${SRC} (log epoch >= ${EPOCH})"
until logged && [[ -f "${SRC}" ]]; do sleep 300; done
echo "ready at $(date)"

source "${REPO_ROOT}/scripts/slurm/common.sh"
cd "${REPO_ROOT}" && python scripts/evaluation/convert_hpm_orig.py "${SRC}" "${DST}"
