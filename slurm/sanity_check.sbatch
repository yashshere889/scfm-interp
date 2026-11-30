#!/bin/bash -l
# Step 1 (shared pipeline): load each checkpoint, reproduce an embedding
# benchmark, verify hooks. One array task per model config.
#   sbatch --array=0-8 slurm/sanity_check.sbatch
#SBATCH -J scfm-sanity
#SBATCH -p gpu-l40s
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH --signal=B:USR1@300
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
MODELS=(uce4 uce33 cellplm scbert nicheformer tf_sapiens tf_metazoa geneformer scgpt)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
run_in "$(model_container "$M")" python -m scfm_interp.cli sanity-check "$M" --cells 2000
