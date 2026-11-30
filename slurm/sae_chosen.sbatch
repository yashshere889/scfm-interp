#!/bin/bash -l
# Step 4b: train the frozen chosen configuration (3 seeds) on the model's other layers.
#   sbatch --export=ALL,MODEL=uce33,LAYER=16,FROM=24 slurm/sae_chosen.sbatch
#SBATCH -J scfm-sae-chosen
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 3-00:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
: "${MODEL:?}" "${LAYER:?}" "${FROM:?}"
run_stage run_in "$(model_container "$MODEL")" python -m scfm_interp.cli sae-train "$MODEL" --layer "$LAYER" --configs chosen --chosen-from "$FROM"
