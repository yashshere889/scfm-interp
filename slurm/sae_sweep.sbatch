#!/bin/bash -l
# Step 4: SAE sweep on one layer. Each array task trains one *group* of the
# 54 configurations ({TopK,BatchTopK} x {4,8,16}x x k{16,32,64} x 3 seeds) on a
# shared live activation stream (100M tokens). Number of groups:
#   N=$(apptainer exec ... python -m scfm_interp.cli sae-groups $MODEL); sbatch --array=0-$((N-1)) ...
# Pre-emptible partitions are fine: the trainer checkpoints every 20 min and on
# SIGUSR1, exits 99, and run_stage requeues the job.
#   sbatch --array=0-5 --export=ALL,MODEL=uce4,LAYER=2 slurm/sae_sweep.sbatch
#SBATCH -J scfm-sae
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 3-00:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
: "${MODEL:?}" "${LAYER:?}"
run_stage run_in "$(model_container "$MODEL")" python -m scfm_interp.cli sae-train "$MODEL" --layer "$LAYER" --group "$SLURM_ARRAY_TASK_ID"
