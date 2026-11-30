#!/bin/bash -l
# Steps 5-6: SAE quality (VE, dead fraction, ERS, probe retention) and the
# pre-registered Pareto-knee choice, frozen with the prereg hash.
#   sbatch --export=ALL,MODEL=uce4,LAYER=2 slurm/sae_eval_select.sbatch
#SBATCH -J scfm-sae-eval
#SBATCH -p gpu-l40s
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x_%j.log
source "$SLURM_SUBMIT_DIR/slurm/_common.sh"; check_submit_dir; load_apptainer; job_banner
: "${MODEL:?}" "${LAYER:?}"
C=$(model_container "$MODEL")
run_in "$C" python -m scfm_interp.cli sae-eval "$MODEL" --layer "$LAYER"
run_in "$C" python -m scfm_interp.cli sae-select "$MODEL" --layer "$LAYER" ${FREEZE:+--freeze}
