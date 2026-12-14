#!/bin/bash
# Submit a full pre-training run as a chain of 12-hour jobs that resume one another.
#
#   ARM=segpool SEED=0 bash scripts/slurm/pretrain.sh
#   ARM=segpool LAMBDA=0 SUFFIX=_lam0 bash scripts/slurm/pretrain.sh
#
# Takes the variables of pretrain.sbatch, plus LINKS (default 8; links left over after the last epoch
# exit at once). Extra arguments go to sbatch. Prints the last job id, for evaluate_run.sh.
source scripts/slurm/common.sh
RUN="${ARM:?set ARM}${EPOCHS:-500}${SUFFIX:-}_stl10_s${SEED:-0}"
for (( i = 1; i <= ${LINKS:-8}; i++ )); do
  id=$(submit --export=ALL --job-name="segpool-pretrain-${RUN}" --dependency=singleton "$@" \
       scripts/slurm/pretrain.sbatch) || exit 1
done
echo "run ${RUN}   last job ${id}"
echo "evaluate it with: bash scripts/slurm/evaluate_run.sh ${RUN} ${id}"
