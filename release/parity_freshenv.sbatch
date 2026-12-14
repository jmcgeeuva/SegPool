#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --constraint=a100|a6000|a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/segpool_release_check/parity_freshenv-%j.out
#
# Fresh-environment check: as parity_pretrain.sbatch, new repo only, run with the env built from env/pretrain.yml.
# Short-run parity: the SAME pretraining command (hpm_orig_pretrain.sbatch's recipe, 2 epochs on
# the 1024-image smoke subset = first 1024 STL-10 images, so the real SAM 2 cache applies) run in
#   old  = learnable_masks/baselines/hpm   (tag paper-asilomar2026)
#   new  = the assembled public repo /hpm
#   old2 = old again, to measure run-to-run noise on this GPU
# for arms segpool and hpm. release/compare_parity.py then compares logs and final weights.
#   sbatch release/parity_pretrain.sbatch <new_repo>
set -uo pipefail
NEW="${1:?new repo path}"
OLD=/sfs/gpfs/tardis/home/tkg5kq/workdir/learnable_masks/baselines/hpm
PY=/scratch/${USER}/segpool_release_check/envs/pretrain/bin/python   # FRESH env built from env/pretrain.yml
DATA=/scratch/${USER}/unimask_runs/external/hpm_data/smoke
OUT=/scratch/${USER}/segpool_release_check/pretrain
mkdir -p "${OUT}"
echo "host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
for arm in segpool; do
  case "${arm}" in
    hpm) ARGS=(--learning_loss --relative) ;;
    segpool) ARGS=(--learning_loss --relative --segpool_shrinkage 0.5 --seg_cache auto) ;;
  esac
  for tree in fresh; do
    DIR="${NEW}/hpm"
    D="${OUT}/${arm}_${tree}"; rm -rf "${D}"; mkdir -p "${D}"
    echo "== ${arm} ${tree} (${DIR})"
    ( cd "${DIR}" && "${PY}" -m torch.distributed.launch --nproc_per_node=1 --master_port=$(( 21000 + SLURM_JOB_ID % 20000 )) \
        main_pretrain.py --batch_size 64 --accum_iter 4 \
        --model mae_vit_base_patch16_dec512d8b --input_size 224 --token_size 14 --mask_ratio 0.75 \
        --epochs 2 --warmup_epochs 1 --blr 1.5e-4 --weight_decay 0.05 \
        --data_path "${DATA}" --output_dir "${D}" --log_dir "${D}/tb" \
        --experiment parity --seed 0 --num_workers 5 "${ARGS[@]}" ) > "${D}/stdout.txt" 2>&1
    echo "exit $?"; tail -2 "${D}/stdout.txt"
  done
done
