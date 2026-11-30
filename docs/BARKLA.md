# Running scfm-interp on Barkla2

Start-to-finish runbook. Every rule below comes from the Research IT Technical
Document Store 2025.1 (sections cited as §n); the scripts in `slurm/` encode them.

## 0. The Barkla rules this project depends on

| Rule | Source | Where it is enforced |
|---|---|---|
| Login node (`barklalogin1`) is for editing and submitting only; long builds and data transfers go on viz nodes (`barklaviz1/2`, < 8 h, <= 8 cores) | §4 | all downloads/builds live in `slurm/viz/` |
| Submit jobs from **scratch or fastscratch**; compute nodes can only write there | §5.1, §8 | `check_submit_dir` in `slurm/_common.sh` |
| `data` (backed up) is **read-only on compute nodes** | §5.1 | results are synced there by `slurm/viz/sync_results_to_data.sh` |
| Quotas: home 75 GB / 100k files; data 2.5 TB / 300k; scratch 2 TB / 300k; fastscratch 500 GB / 500k | §5.1 | `storage_budget_gb` + `paths.check_budget` |
| Job scripts start `#!/bin/bash -l`, then `module purge` before `module load` | §7.1, §8 | every `.sbatch` |
| GPU jobs: `-p <partition> -N 1 --gres=gpu:N`; do **not** request CPUs or memory | §14.4 | every GPU `.sbatch` |
| Max wall clock 3 days (must be set explicitly; default 8 h) | §8, §9 | `#SBATCH -t` in every script |
| <= 1000 jobs per user, array tasks count individually | §11 | SAE sweep trains *groups* of configs per task |
| Low-priority GPU partitions are pre-empted and **requeued** | §9.4, §14.2 | checkpoints every 20 min + on `SIGUSR1`; exit 99 -> `scontrol requeue` |
| Containers: `module load apptainer/1.3.6`, `--nv`, bind Lustre mounts explicitly | §17.1 | `run_in` in `slurm/_common.sh` |
| Set `OMP_NUM_THREADS` explicitly (otherwise 168 threads) | §8 | `_common.sh`, `exp1_annotate.sbatch` |

GPU partitions open to all users (§14.6):

| Partition | GPUs per node | Nodes | Limit | Use here |
|---|---|---|---|---|
| `gpu-h100` | 4x H100 80 GB (7.68 TB local NVMe) | 3 | 3 days | activation extraction (UCE-33 needs 80 GB), SAE sweeps |
| `gpu-l40s` | 2x L40S 48 GB (3.84 TB local NVMe) | 4 | 3 days | sanity checks, probes, Gate 1, Experiment 2 |
| `gpu-a100-lowbig` | 4x A100 80 GB | 4 | 1 day, pre-emptible | overflow SAE groups (resume on requeue) |
| `gpu-a-lowsmall` | 2x A100 80 GB / 2x A40 48 GB | 8 | 1 day, pre-emptible | overflow (`--gres=gpu:a100:1` to force A100) |
| `gpu-v100` | 4x V100 16 GB | 1 | 3 days | not used (no bf16, too little memory) |

CPU-bound steps (feature annotation) use partition `nodes` (168 cores, 3 days).

## 1. Storage layout

```
/mnt/scratch/users/$USER/scfm-interp/          2 TB    work tier (submit jobs from here)
    repo/            git clone of this repository (submit from here)
    raw/             Census sample, Perturb-seq subset, ground truth, annotations
    activations/     10M-token float16 caches (largest item, ~0.85 TB total, see docs/STORAGE.md)
    sae/ results/ logs/
/mnt/fastscratch/users/$USER/scfm-interp/      500 GB  fast tier
    containers/      one .sif per model (1 inode each)
    checkpoints/     pretrained model weights
    hf_cache/
/mnt/data1/users/$USER/scfm-interp/            2.5 TB  backed up, read-only from compute
    final SAE weights, selections, feature tables, summaries (synced from a viz node)
```

fastscratch has no disk redundancy (§5.1.6). Everything on it can be rebuilt from
this repository (containers, downloads); nothing irreplaceable lives there.

## 2. One-time setup (viz node)

```bash
ssh <user>@barklaviz1.liv.ac.uk
mkdir -p /mnt/scratch/users/$USER/scfm-interp && cd /mnt/scratch/users/$USER/scfm-interp
git clone <repo-url> repo && cd repo
```

1. **Check the GPU driver** so container PyTorch builds match it:
   `srun -p gpu-l40s -N 1 --gres=gpu:1 -t 00:05:00 --pty nvidia-smi` (read "CUDA Version").
2. **Build containers** (`TORCH_INDEX=https://download.pytorch.org/whl/cu121` for older drivers):
   ```bash
   bash slurm/viz/build_containers.sh            # all, or: ... uce scbert
   ```
3. **Download weights**: `bash slurm/viz/download_checkpoints.sh` (UCE, TranscriptFormer,
   Geneformer are scripted; scGPT, scBERT, CellPLM and Nicheformer need the links printed by
   `download_checkpoints.sh manual`).
4. **Data**: `bash slurm/viz/download_data.sh`, then the files it lists, then
   `bash slurm/viz/prepare_perturbseq.sh`.
5. **Activation corpus**: `bash slurm/viz/census_sample.sh` (resumable; re-run after the 8 h limit).

## 3. Pipeline order (from the plan's timeline)

```bash
cd /mnt/scratch/users/$USER/scfm-interp/repo && mkdir -p logs
sbatch --array=0-8 slurm/sanity_check.sbatch        # Month 1: checkpoints load + reproduce benchmark
sbatch slurm/gate1.sbatch                           # Months 1-3: Gate 1 controls (QUICK=1 for smoke)
sbatch --array=0-8 slurm/probe_layers.sbatch        # best cell-type probe layer per model
bash slurm/submit_model_pipeline.sh uce4 2          # pilot: extract -> SAE sweep -> eval/select
# inspect sae/uce4/layer_2/metrics.csv, then freeze (pre-registration):
sbatch --export=ALL,MODEL=uce4,LAYER=2,FREEZE=1 slurm/sae_eval_select.sbatch
```

Repeat per model. Experiment 2 only after Gate 1 passes **and** selections are frozen:

```bash
sbatch --export=ALL,STAGE=prepare,CELL_LINE=k562,GT=trrust slurm/exp2.sbatch
sbatch --export=ALL,STAGE=run,MODEL=uce33,LAYER=24 slurm/exp2.sbatch
sbatch --export=ALL,STAGE=run,MODEL=uce33,LAYER=24,RANDOM_INIT=1 slurm/exp2.sbatch
sbatch --export=ALL,STAGE=run,BASELINE=coexpr_nmf,MATCH=uce33,LAYER=24 slurm/exp2.sbatch
sbatch --export=ALL,STAGE=summary slurm/exp2.sbatch
```

Monitor with `squeue -u $USER`, quotas with `/opt/apps/user_tools/display_disk_usage_quotas.sh`.
After milestones: `bash slurm/viz/sync_results_to_data.sh` (viz node).

## 4. Pilot first (plan, Month 1)

Before scaling, run UCE 4-layer end to end and compare its GPU-hours with the plan's
compute table (1,200-2,100 A100-hours overall). `sacct -j <jobid> --format=JobID,Elapsed,AllocTRES`
gives elapsed time per stage.
