#!/bin/bash -l
# Best cell-type probe layer per model (needed for the early/mid/late+probe layer rule).
#   sbatch --array=0-8 slurm/probe_layers.sbatch
#SBATCH -J scfm-probe
#SBATCH -p gpu-l40s
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%A_%a.log
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
MODELS=(uce4 uce33 cellplm scbert nicheformer tf_sapiens tf_metazoa geneformer scgpt)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
run_in "$(model_container "$M")" python -m scfm_interp.cli probe-layers "$M"
