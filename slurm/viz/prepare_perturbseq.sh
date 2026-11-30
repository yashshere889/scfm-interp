#!/bin/bash
# Shrink the genome-wide K562 file to TF perturbations + controls (viz node, < 8h,
# <= 8 cores). TF list = TRRUST u DoRothEA A-B regulators.
set -euo pipefail
module purge; module load apptainer/1.3.6
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=/mnt/scratch/users/$USER/scfm-interp/raw
IN=${1:-$R/perturbseq/K562_gwps_raw_singlecell_01.h5ad}
apptainer exec --bind /mnt/scratch,/mnt/fastscratch,"$REPO" --env PYTHONPATH="$REPO/src" \
  /mnt/fastscratch/users/$USER/scfm-interp/containers/analysis.sif python - <<PY
from scfm_interp.data import ground_truth as gt
from scfm_interp.data.perturbseq import subset_perturbseq
tfs = set(gt.load_trrust("$R/ground_truth/trrust_rawdata.human.tsv")) | set(gt.load_dorothea("$R/ground_truth/dorothea_hs_ABCDE.csv"))
n = subset_perturbseq("$IN", "$R/perturbseq/K562_gwps_tf_subset.h5ad", tfs)
print("kept", n, "cells")
PY
