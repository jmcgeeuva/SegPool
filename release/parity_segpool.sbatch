#!/bin/bash
#SBATCH --account=eng_viva
#SBATCH --partition=gpu
#SBATCH --constraint=a100|a6000|a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/segpool_release_check/parity_segpool-%j.out
#
# Short-run parity, second job: SegPool needs a SAM 2 cache with exactly as many images as the dataset,
# so it runs on segcache_smoke (the first 1024 label maps of the real STL-10 cache, verified equal) with
# the 1024-image smoke subset. Trees: old, new, old2 (noise floor), fresh (new repo + env from
# env/pretrain.yml); plus HPM in the fresh env. Same GPU for all (one job).
#   sbatch release/parity_segpool.sbatch <new_repo>
set -uo pipefail
NEW="${1:?new repo path}"
OLD=/sfs/gpfs/tardis/home/tkg5kq/workdir/learnable_masks/baselines/hpm
PY_PAPER=/scratch/${USER}/.conda/envs/hpm_orig/bin/python
PY_FRESH=/scratch/${USER}/segpool_release_check/envs/pretrain/bin/python
DATA=/scratch/${USER}/unimask_runs/external/hpm_data/smoke
CACHE=/scratch/${USER}/segpool_release_check/segcache_smoke/stl10/pretrain_sam2_224
OUT=/scratch/${USER}/segpool_release_check/pretrain
echo "host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
run() {  # arm tree dir python
  local arm=$1 tree=$2 dir=$3 py=$4 ARGS
  case "${arm}" in
    hpm) ARGS=(--learning_loss --relative) ;;
    segpool) ARGS=(--learning_loss --relative --segpool_shrinkage 0.5 --seg_cache "${CACHE}") ;;
  esac
  local D="${OUT}/${arm}_${tree}"; rm -rf "${D}"; mkdir -p "${D}"
  echo "== ${arm} ${tree} (${dir}, ${py})"
  ( cd "${dir}" && "${py}" -m torch.distributed.launch --nproc_per_node=1 --master_port=$(( 21000 + SLURM_JOB_ID % 20000 )) \
      main_pretrain.py --batch_size 64 --accum_iter 4 \
      --model mae_vit_base_patch16_dec512d8b --input_size 224 --token_size 14 --mask_ratio 0.75 \
      --epochs 2 --warmup_epochs 1 --blr 1.5e-4 --weight_decay 0.05 \
      --data_path "${DATA}" --output_dir "${D}" --log_dir "${D}/tb" \
      --experiment parity --seed 0 --num_workers 5 "${ARGS[@]}" ) > "${D}/stdout.txt" 2>&1
  echo "exit $?"
}
run segpool old   "${OLD}"      "${PY_PAPER}"
run segpool new   "${NEW}/hpm"  "${PY_PAPER}"
run segpool old2  "${OLD}"      "${PY_PAPER}"
run segpool fresh "${NEW}/hpm"  "${PY_FRESH}"
run hpm     fresh "${NEW}/hpm"  "${PY_FRESH}"
