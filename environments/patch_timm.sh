#!/bin/bash
# timm 0.3.2 imports torch._six, which torch>=1.9 removed. HPM's README links this one-line fix:
# https://github.com/rwightman/pytorch-image-models/issues/420#issuecomment-776459842
#   bash environments/patch_timm.sh [conda env name or prefix path, default segpool-pretrain]
set -euo pipefail
ENV="${1:-segpool-pretrain}"
if [[ "${ENV}" == */* ]]; then SEL=(-p "${ENV}"); else SEL=(-n "${ENV}"); fi
SITE="$(conda run "${SEL[@]}" python -c 'import site; print(site.getsitepackages()[0])')"
F="${SITE}/timm/models/layers/helpers.py"
sed -i 's/^from torch._six import container_abcs$/import collections.abc as container_abcs  # timm 0.3.2 fix for torch>=1.9 (HPM README)/' "${F}"
grep -q "^import collections.abc as container_abcs" "${F}" && echo "patched ${F}"
