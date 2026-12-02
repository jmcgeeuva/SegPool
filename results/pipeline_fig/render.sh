#!/bin/bash
# Build the SegPool pipeline figure and copy it into the Overleaf paper.
#   bash results/pipeline_fig/render.sh
# pptx (editable) -> pdf (LibreOffice in an Apptainer container; the cluster's own LibreOffice
# has no Impress) -> png at 300 dpi -> paper/<overleaf id>/fig/pipeline.{png,pdf}
# Container: apptainer pull /scratch/$USER/containers/libreoffice.sif docker://linuxserver/libreoffice:latest
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
PAPER="$(cd "$D/../../paper/6b0ecba4972b823f21f2b7e1" && pwd)"
SIF="/scratch/${USER}/containers/libreoffice.sif"
~/.conda/envs/bound/bin/python "$D/make_panels.py" >/dev/null   # panels from the real SegPool model (make_crops.py = old poster crops)
node "$D/build_pipeline.js"
module load apptainer 2>/dev/null || true
apptainer exec "$SIF" soffice --headless --convert-to pdf --outdir "$D" "$D/segpool_pipeline.pptx"
pdftoppm -r 300 -png -singlefile "$D/segpool_pipeline.pdf" "$D/segpool_pipeline"
cp "$D/segpool_pipeline.png" "$PAPER/fig/pipeline.png"
cp "$D/segpool_pipeline.pdf" "$PAPER/fig/pipeline.pdf"
echo "copied to $PAPER/fig/pipeline.{png,pdf}"
