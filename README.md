# scfm-interp

Code for **"Interpretability of unstudied single-cell foundation models: experiment plan"**:
do UCE, CellPLM, scBERT, Nicheformer and TranscriptFormer encode directed gene
regulation, or only co-expression and cell identity? Geneformer V2-316M and scGPT
whole-human run through the same pipeline as reference arms (independent replication
of the 2026 audits).

Runs on the University of Liverpool **Barkla2** cluster: see [`docs/BARKLA.md`](docs/BARKLA.md).

## Layout

```
configs/
  project.yaml        Barkla storage tiers, budgets, partitions, seed
  pipeline.yaml       corpus / activation / SAE sweep / data paths / Gate 1 scale
  prereg.yaml         PRE-REGISTERED analysis choices (hash-locked into SAE selections)
  models/*.yaml       one per model: checkpoint paths, container, layer rule, benchmark
src/scfm_interp/
  models/             adapters: uce, cellplm, scbert, nicheformer, transcriptformer, geneformer, scgpt, toy
                      base.py = common interface (tokenise, hook/patch residual streams, twins)
  activations/        token sampling, streaming to SAE training, 10M-token float16 caches
  sae/                TopK / BatchTopK SAEs, multi-config trainer, ERS & quality metrics,
                      Pareto-knee selection + freezing, seed/cross-model matching
  stats/              Wilson / bootstrap, BH, (adaptive) permutation tests, matched nulls, enrichment
  data/               Census sampling, Perturb-seq, TRRUST/DoRothEA/ChIP-Atlas, annotations,
                      orthologs, covariates, spatial, shared vocabulary
  baselines/          co-expression dictionary (ICA/NMF), scVI-LDVAE
  experiments/
    exp1_atlas/       feature taxonomy (H1), per-cell-type features, universality, steering
    exp2_crispri/     CRISPRi target-specificity test (H2, H3), baselines, in-silico, replication
    exp3_probes/      3a CellPLM attention, 3b Nicheformer niche, 3c TranscriptFormer, 3d UCE, 3e scBERT
    exp4_controls/    Gate 1: GRN simulator + copula null + toy model; sham, robustness, leakage
  cli.py              `scfm <stage>` - every stage idempotent and resumable
containers/*.def      Apptainer definitions (one per model + analysis), upstream commits pinned
slurm/                sbatch scripts per stage + viz-node build/download/sync scripts
docs/                 BARKLA runbook, methods notes (decisions/deviations), storage, pre-registration
tests/                CPU tests (upstream-code tests run when SCFM_UPSTREAM_REFS is set)
```

## Status

Implemented and tested on CPU with synthetic data and small randomly initialised
models built from the real upstream code (UCE, scBERT, CellPLM). Not yet run on
Barkla: checkpoints, Census, Perturb-seq and spatial data are downloaded there
(`slurm/viz/`). Open decisions are listed in [`docs/METHODS_NOTES.md`](docs/METHODS_NOTES.md).

## Local development

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
```
