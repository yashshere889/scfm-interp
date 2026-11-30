#!/bin/bash -l
# Gate 1 (end of Month 3): SERGIO-style GRN positive control + Gaussian-copula
# negative control through the full Experiment 2 test. Must pass before any
# target model is scored.
#   sbatch slurm/gate1.sbatch            (QUICK=1 for a small smoke run)
#SBATCH -J scfm-gate1
#SBATCH -p gpu-l40s
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH --signal=B:USR1@600
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
run_stage run_in analysis.sif python -m scfm_interp.cli gate1 ${QUICK:+--quick}
