#!/bin/bash
# Draw the ~2M-cell activation corpus from CellxGene Census (viz node; resumable:
# re-run after the 8h viz-node limit and finished parts are skipped).
set -euo pipefail
module purge; module load apptainer/1.3.6
REPO=$(cd "$(dirname "$0")/../.." && pwd)
apptainer exec --bind /mnt/scratch,/mnt/fastscratch,"$REPO" --env PYTHONPATH="$REPO/src" \
  /mnt/fastscratch/users/$USER/scfm-interp/containers/analysis.sif \
  nice -n 10 python -m scfm_interp.cli census-sample "$@"
