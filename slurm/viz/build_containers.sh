#!/bin/bash
# Build all model containers ONCE on a viz node (barklaviz1/2), never on the login
# node: Barkla's connection guide says long builds/transfers belong on viz nodes and
# tasks overloading login/viz nodes are killed. Images go to fastscratch (one .sif =
# one inode; home is 75GB/100k files).
#
#   ssh <user>@barklaviz1.liv.ac.uk
#   cd /mnt/scratch/users/$USER/scfm-interp && bash slurm/viz/build_containers.sh [name ...]
#
# Pick the PyTorch wheel index for Barkla's NVIDIA driver first: run `nvidia-smi` in an
# interactive GPU job (srun -p gpu-l40s -N 1 --gres=gpu:1 --pty nvidia-smi) and read
# "CUDA Version". cu126 needs driver >= 560-ish; use cu121/cu118 for older drivers.
set -euo pipefail
module purge
module load apptainer/1.3.6
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=/mnt/fastscratch/users/$USER/scfm-interp/containers
mkdir -p "$OUT"
export APPTAINER_CACHEDIR=/mnt/fastscratch/users/$USER/apptainer_cache
export APPTAINER_TMPDIR=/tmp/users/$USER/apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
NAMES=${*:-analysis uce cellplm scbert nicheformer transcriptformer geneformer scgpt}
for n in $NAMES; do
  if [[ -f "$OUT/$n.sif" && -z "${REBUILD:-}" ]]; then echo "exists: $OUT/$n.sif"; continue; fi
  args=()
  [[ "$n" != scgpt ]] && args+=(--build-arg "TORCH_INDEX=$TORCH_INDEX")
  echo "building $n"
  nice -n 10 apptainer build "${args[@]}" "$OUT/$n.sif" "$REPO/containers/$n.def"
done
ls -lh "$OUT"
