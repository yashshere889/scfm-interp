#!/bin/bash -l
# Step 2: 10M-token float16 analysis caches for a model's analysis layers.
# UCE 33-layer at batch 25 needs an 80GB card -> gpu-h100 (plan compute table).
#   sbatch --export=ALL,MODEL=uce33 slurm/extract.sbatch
#SBATCH -J scfm-extract
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 3-00:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH --signal=B:USR1@600
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
: "${MODEL:?set MODEL=<config name>}"
run_stage run_in "$(model_container "$MODEL")" python -m scfm_interp.cli extract "$MODEL"
