#!/bin/bash
# Build the method figure: panels -> editable slide -> PDF -> PNG, all in this folder.
#   bash scripts/figures/pipeline/render.sh [predictor_maps_e499.npz]
# Needs node (run `npm install` in this folder once), LibreOffice with Impress, and pdftoppm.
# Without an argument it uses the panels already in assets/.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
[[ $# -gt 0 ]] && python "$D/make_panels.py" --maps "$1"
node "$D/build_pipeline.js"
${SOFFICE:-soffice} --headless --convert-to pdf --outdir "$D" "$D/segpool_pipeline.pptx"
pdftoppm -r 300 -png -singlefile "$D/segpool_pipeline.pdf" "$D/segpool_pipeline"
