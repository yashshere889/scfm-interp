#!/bin/bash
# Copy small, final artefacts (frozen SAE weights, selections, metrics, feature tables,
# experiment summaries) from scratch to the backed-up data area. data is read-only on
# compute nodes, so run this on a viz or login node.
set -euo pipefail
S=/mnt/scratch/users/$USER/scfm-interp
D=/mnt/data1/users/$USER/scfm-interp
mkdir -p "$D"
rsync -a --prune-empty-dirs \
  --include='*/' --include='selection.json' --include='metrics.csv' --include='class_shares.csv' \
  --include='feature_*.csv' --include='feature_*.json' --include='sae.pt' --include='config.json' \
  --include='*.jsonl' --include='summary.json' --include='gate1.json' --include='*.json' \
  --exclude='trainer_state.pt' --exclude='shard_*' --exclude='meta_*' --exclude='*' \
  "$S/sae" "$S/results" "$D/"
/opt/apps/user_tools/display_disk_usage_quotas.sh || true
