#!/bin/bash
# Chain the per-model pipeline with Slurm dependencies (run on the login node:
# submitting is light work). Usage:
#   bash slurm/submit_model_pipeline.sh uce4 2        # model, sweep layer (probe-best)
# Stops before freezing: inspect metrics.csv, then submit sae_eval_select with FREEZE=1.
set -euo pipefail
MODEL=$1; LAYER=$2
cd "$(dirname "$0")/.."
mkdir -p logs
ex=$(sbatch --parsable --export=ALL,MODEL="$MODEL" slurm/extract.sbatch)
N=${NGROUPS:-6}
sw=$(sbatch --parsable --array=0-$((N-1)) --export=ALL,MODEL="$MODEL",LAYER="$LAYER" slurm/sae_sweep.sbatch)
ev=$(sbatch --parsable --dependency=afterok:$ex:$sw --export=ALL,MODEL="$MODEL",LAYER="$LAYER" slurm/sae_eval_select.sbatch)
echo "extract=$ex sweep=$sw eval=$ev"
