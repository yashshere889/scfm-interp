#!/bin/bash -l
# Generic runner: any `scfm` stage inside a container.
#   sbatch --export=ALL,SIF=uce.sif,CMD="exp3 rsa --model uce33 --layers 4 16 32 --reference esm2 --ref-path ..." slurm/run.sbatch
#   sbatch -p nodes -n 32 --gres=gpu:0 ... (CPU-only stages: override partition on the command line)
#SBATCH -J scfm-run
#SBATCH -p gpu-l40s
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH --signal=B:USR1@300
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
: "${SIF:?container, e.g. analysis.sif}" "${CMD:?scfm subcommand and args}"
# shellcheck disable=SC2086
run_stage run_in "$SIF" python -m scfm_interp.cli $CMD
