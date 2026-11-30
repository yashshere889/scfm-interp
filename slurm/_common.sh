#!/bin/bash
# Shared helpers sourced by every sbatch script. Encodes Barkla2 rules from the
# Research IT Technical Document Store (2025.1):
#   * jobs are submitted from scratch/fastscratch (Slurm guide §8)       -> check_submit_dir
#   * `#!/bin/bash -l` + `module purge` before loading modules (§7.1, §8) -> in each script
#   * GPU jobs: request partition, -N 1, --gres only; CPUs/memory are
#     allocated from the GPU count - do not request them (GPU guide §14.4)
#   * containers: module apptainer/1.3.6, --nv for GPUs, bind the Lustre
#     mounts explicitly (only $HOME is bound by default) (Apptainer guide §17.1)
#   * pre-emptible partitions (gpu-a100-lowbig, gpu-a-lowsmall, gpu-l40s-low)
#     requeue jobs (§14.2): our stages checkpoint and resume; exit code 99 = "checkpointed, requeue me"
set -euo pipefail

: "${SCFM_REPO:=${SLURM_SUBMIT_DIR:-$PWD}}"
export SCFM_REPO
export SCFM_SCRATCH="/mnt/scratch/users/$USER/scfm-interp"
export SCFM_FASTSCRATCH="/mnt/fastscratch/users/$USER/scfm-interp"
export SCFM_CONTAINERS="$SCFM_FASTSCRATCH/containers"
export SCFM_CHECKPOINTS="$SCFM_FASTSCRATCH/checkpoints"
export SCFM_RAW="$SCFM_SCRATCH/raw"
export HF_HOME="$SCFM_FASTSCRATCH/hf_cache"
export HF_HUB_OFFLINE=1            # compute nodes: everything is pre-downloaded on a viz node
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"   # never let OpenMP grab all 168 cores

check_submit_dir() {
  case "$SLURM_SUBMIT_DIR" in
    /mnt/scratch/*|/mnt/fastscratch/*) ;;
    *) echo "ERROR: submit from scratch or fastscratch (Barkla Slurm guide §8), not $SLURM_SUBMIT_DIR" >&2; exit 2 ;;
  esac
}

load_apptainer() {
  module purge
  module load apptainer/1.3.6
}

# run_in <container.sif> <command...>: run inside a model container with GPUs and Lustre mounts
run_in() {
  local sif="$SCFM_CONTAINERS/$1"; shift
  [[ -f "$sif" ]] || { echo "ERROR: container $sif missing - build it on a viz node (slurm/viz/build_containers.sh)" >&2; exit 3; }
  local binds="/mnt/scratch,/mnt/fastscratch,$SCFM_REPO"
  [[ -d /mnt/data1 ]] && binds="$binds,/mnt/data1"
  [[ -d "/tmp/users/$USER" ]] && binds="$binds,/tmp/users/$USER"
  apptainer exec --nv --bind "$binds" \
    --env SCFM_CHECKPOINTS="$SCFM_CHECKPOINTS",SCFM_RAW="$SCFM_RAW",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,PYTHONPATH="$SCFM_REPO/src",PYTHONUNBUFFERED=1,OMP_NUM_THREADS="$OMP_NUM_THREADS",SCFM_PATHS_SCRATCH="$SCFM_SCRATCH",SCFM_PATHS_FASTSCRATCH="$SCFM_FASTSCRATCH" \
    "$sif" "$@"
}

# model_container <model-config-name>: container file named in configs/models/<name>.yaml
model_container() {
  grep -E '^container:' "$SCFM_REPO/configs/models/$1.yaml" | awk '{print $2}'
}

# run a stage; if it exits 99 (checkpointed on SIGUSR1/SIGTERM) requeue the job
run_stage() {
  set +e
  "$@"
  local rc=$?
  set -e
  if [[ $rc -eq 99 ]]; then
    echo "stage checkpointed; requeueing job $SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  return $rc
}

job_banner() {
  echo "job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} on ${SLURM_NODELIST:-$(hostname)} partition ${SLURM_JOB_PARTITION:-?}"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
}
