# Pre-registration

The plan requires that shared-pipeline steps 5-7 (SAE quality, SAE choice,
feature annotation) and the Experiment 2 scoring rule are fixed **before** any
CRISPRi result is examined (otherwise SAE choice can leak information, as
attention-head selection did for scPRINT).

## What is frozen
`configs/prereg.yaml` holds every analysis parameter (quality gates, Pareto-knee
selection rule, enrichment thresholds, the Experiment 2 test, hit rule, direction
metric, replication rule, hypothesis thresholds, Gate 1 criteria).

## How freezing is enforced
1. `scfm sae-select MODEL --layer L --freeze` writes `selection.json` containing the
   choice, a hash of the metrics table, the hash of `configs/prereg.yaml` and the
   git commit.
2. A frozen selection cannot be overwritten (`FileExistsError`); re-selection
   requires deleting the file deliberately, which should be recorded below.
3. `scfm exp2-run` calls `assert_frozen`, which refuses to run if no selection
   exists or if `prereg.yaml` changed after freezing.

Suggested: deposit `configs/prereg.yaml` (and its hash, `scfm info`) on OSF before
Gate 2 data are touched.

## Pending decisions before the first freeze
`pending_decisions` in `configs/prereg.yaml` lists what is unresolved; freezing is
refused while it is non-empty. Currently: the Experiment 2 permutation resolution
(METHODS_NOTES A1). A2 (own-expression confound) was decided: match on |logFC|.

## Deviation log
| Date | Item | Change | Reason | Approved by |
|---|---|---|---|---|
| (pending) | Exp 2 permutation test | proposed: adaptive shuffles (10k -> up to 1M) + label-independent activity filter | 10k shuffles cannot pass BH across ~20k features (METHODS_NOTES A1) | pending discussion |
| 2026-11-30 | Exp 2 non-target matching | add \|logFC\| in the knockdown as a matching covariate; drop "not DE" requirement | own-expression confound: an expression-only readout detected 20/20 simulated regulators (METHODS_NOTES A2) | PI |
