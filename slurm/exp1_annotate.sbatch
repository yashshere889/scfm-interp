#!/bin/bash -l
# Experiment 1 annotation is CPU-bound (enrichment, AUROC): run on the CPU
# partition 'nodes' (168 cores, 3-day limit). One node, threads = cores requested.
#   sbatch --export=ALL,MODEL=uce4,LAYER=2 slurm/exp1_annotate.sbatch
#SBATCH -J scfm-exp1
#SBATCH -p nodes
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x_%j.log
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
export OMP_NUM_THREADS=$SLURM_NTASKS
: "${MODEL:?}" "${LAYER:?}"
run_in analysis.sif python -m scfm_interp.cli exp1-annotate "$MODEL" --layer "$LAYER" --seed-sweep
