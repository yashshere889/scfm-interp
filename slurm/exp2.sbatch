#!/bin/bash -l
# Experiment 2 for one readout. Prepare inputs once per (cell line, ground truth):
#   sbatch --export=ALL,STAGE=prepare,CELL_LINE=k562,GT=trrust slurm/exp2.sbatch
# then one job per model/layer/baseline:
#   sbatch --export=ALL,STAGE=run,MODEL=uce33,LAYER=24 slurm/exp2.sbatch
#   sbatch --export=ALL,STAGE=run,MODEL=uce33,LAYER=24,RANDOM_INIT=1 slurm/exp2.sbatch
#   sbatch --export=ALL,STAGE=run,BASELINE=coexpr_nmf,MATCH=uce33,LAYER=24 slurm/exp2.sbatch
#   sbatch --export=ALL,STAGE=summary slurm/exp2.sbatch
#SBATCH -J scfm-exp2
#SBATCH -p gpu-l40s
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.log
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
CL=${CELL_LINE:-k562}; GT=${GT:-trrust}
case "${STAGE:?prepare|run|summary}" in
  prepare) run_in analysis.sif python -m scfm_interp.cli exp2-prepare --cell-line "$CL" --gt "$GT" ;;
  run)
    if [[ -n "${BASELINE:-}" ]]; then
      run_in analysis.sif python -m scfm_interp.cli exp2-run --baseline "$BASELINE" --match-model "$MATCH" --layer "$LAYER" --cell-line "$CL" --gt "$GT"
    else
      run_in "$(model_container "$MODEL")" python -m scfm_interp.cli exp2-run "$MODEL" --layer "${LAYER:-0}" ${RANDOM_INIT:+--random-init} --cell-line "$CL" --gt "$GT"
    fi ;;
  summary) run_in analysis.sif python -m scfm_interp.cli exp2-summary --cell-line "$CL" --gt "$GT" ;;
esac
