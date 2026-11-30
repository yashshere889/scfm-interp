# Methods notes: implementation decisions, deviations and open questions

Everything here is a place where the plan left a choice open, or where implementing
it exposed a problem. Items marked **NEEDS PI DECISION** change the pre-registered
analysis and must be settled before the first SAE selection is frozen.

## A. Problems found while implementing

### A1. The Experiment 2 test cannot reject anything as written (PENDING - discuss)
The plan: permutation test with 10,000 shuffles per feature, BH at 5% across
features. With m features BH can only reject at p <= 0.05/m. A permutation p-value
is at least 1/(n_perm + 1) = 1e-4, while BH needs ~2.5e-6 for m = 20,480 (UCE 16x).
So **no feature of any model can ever pass**, and every TF would be a non-hit by
construction. The small Gate 1 run showed exactly this (minimum q pinned at
m/(n_perm+1)).

Status: **pending discussion** (`pending_decisions` in `configs/prereg.yaml`;
`sae-select --freeze` is refused until it is resolved). Proposed fix, implemented
and switched on in the current file so Gate 1 can be run:
* **adaptive permutations**: 10,000 shuffles for every feature, then features near
  the BH boundary get more shuffles (x10 per round) until >= 20 exceedances or
  1,000,000 shuffles; p-values remain exact permutation p-values;
* **independent filtering**: only features active in >= 1% of (cell, gene) entries,
  pooled over targets + non-targets and both groups, are tested. The filter never
  looks at target labels, so FDR control is preserved (Bourgon et al. 2010).

Alternatives if preferred: max-statistic (Westfall-Young) permutation for FWER
(works with 10,000 shuffles, more conservative), or GPD tail approximation of the
permutation null.

### A2. Own-expression confound in Experiment 2 (DECIDED 2026-11-30: match on |logFC|)
Target genes are often differentially expressed in the knockdown; matched
non-targets are by construction *not* DE. Any representation that reflects a gene's
own input expression therefore responds more at targets than at non-targets. In the
simulated GRN world the co-expression dictionary (whose gene-level activation is
the gene's own expression times a loading) scores **20/20** regulators. The plan
already guards against this by requiring models to beat all three baselines, but
the consequence is that "beats the co-expression baseline" will be very hard for
any model, and the Gate 1 positive-control criterion (>= 50% detected) is
satisfiable by an own-expression readout. Options:
1. keep the plan (models must beat baselines; report all);
2. additionally match non-targets on |logFC| in the knockdown (compare targets with
   equally changed non-targets), which isolates regulation-specific structure;
3. use only targets that are not DE themselves (tests whether the model "knows" a
   relationship the input does not show).
**Decision: option 2.** Non-targets are matched on how much they changed in the
same knockdown, in addition to expression, annotation degree, gene length and GC
(`nontargets.match_on_abs_change: true`). This replaces the plan's "not
differentially expressed" requirement (`exclude_de_q: null`), which cannot hold
at the same time; known targets from any source remain excluded. Gate 1 uses the
same rule, so the positive control tests exactly this version.

Operationalisation (tuned on the simulated GRN, never on real CRISPRi data):
* change = |standardised mean difference| of the gene's own log-normalised
  expression, perturbed vs matched controls (the same scale as the test's |d|;
  raw |logFC| left targets more changed than non-targets);
* weighted nearest-neighbour matching without replacement on standardised
  covariates, change weighted x10, no exact strata, 1 non-target per target.
  Balance on 1,000 simulated genes: exact strata SMD 0.36-0.80; weighted NN with 2
  per target 0.17; with 1 per target 0.12. Per-TF SMDs are stored with the inputs
  (`balance`) and should be reported; in K562 (~15k genes, many indirectly
  affected genes) balance should be easier to achieve.

### A3. TranscriptFormer causal-order test is trivial as written (3c)
The attention mask is causal, so a TF placed after a target cannot influence the
target's position at all; "respond more with the TF placed first" holds for any
causal model. Implemented instead: influence(TF -> target) with the TF earlier vs
influence(target -> TF) with the target earlier, for Perturb-seq-supported pairs
against matched non-regulatory pairs (asymmetry beyond baseline).

### A4. bio-sae decoder normalisation
The reference SAE (`bio-sae/src/sae_model.py`) normalises `W_dec.weight` along
dim=1 of a (d_model, n_features) matrix, i.e. across features rather than per
feature. Our SAE normalises each feature's decoder vector. Atlas export to the
bio-sae checkpoint format is provided (`SparseAutoencoder.export_bio_sae`).

### A5. Upstream quirks reproduced deliberately
* UCE passes a float `src_key_padding_mask = 1 - mask`, which PyTorch adds to
  attention logits (+1 on padding) rather than masking it. Reproduced; our explicit
  attention honours the same semantics.
* Nicheformer's `get_embeddings` mean-pools the last layer over positions 3:
  *including padding*. Reproduced (`exclude_padding=False`), alternative available.
* scBERT's Performer calls `torch.qr`, removed in recent PyTorch. The container
  patches it to `torch.linalg.qr`; the projection matrix is a checkpoint buffer, so
  results are unchanged. Its `output_attentions` path recomputes attention on the
  already-updated residual (bug), so attention is rebuilt from random features.

## B. Choices the plan left open (defaults chosen, change in configs)

| Item | Default | Where |
|---|---|---|
| Embedding Recovery Score | (cos(e_rec,e) - cos(e_abl,e)) / (1 - cos(e_abl,e)), mean-ablation reference | `sae/metrics.py` - **verify against ETH code** |
| SAE choice on the Pareto front | knee point of L0 vs ERS; median-ERS seed | `sae/select.py`, prereg |
| Effect size | \|standardised mean difference\| per (gene, feature) | prereg |
| Non-targets per target | 2, matched on expression, annotation degree, gene length, GC | prereg |
| TF-own-token exclusion | statistic with TF removed < 50% of original, or p >= 0.05 | prereg |
| "Correct direction" (Gate 1) | sign agreement minus agreement expected from marginal sign rates > 0 | `specificity.direction_agreement` |
| Feature classes | multi-label + primary with priority artifact > technical > identity > family/pathway | `exp1_atlas/features.py` |
| Token sampling for full-panel models | expressed genes only (scBERT includes all 16,906 panel genes as tokens) | `scbert.yaml: sample_expressed_only` |
| Nicheformer layers | all 12 (plan lists none for it; layers 9-10 matter for 3b) | `nicheformer.yaml` |
| Layer rule "early/middle/late" | round(0.15 (L-1)), round((L-1)/2), L-1, plus probe-best | `activations.resolve_layers` |
| Geneformer cell embedding | mean over gene tokens, penultimate layer (EmbExtractor defaults) | `geneformer.yaml` |
| scBERT cell embedding | mean final residual (paper uses a fine-tuned head) | `scbert.py` |
| Steering clamp | SAE-space edit to the feature's 99th percentile at all gene positions; success = projection toward target type > 95th pct of random-feature clamps | `exp1_atlas/steering.py` |
| Niche labels (if absent) | k-means (k = 10) on 20-NN neighbourhood composition | `data/spatial.py` |
| Nicheformer sex-dimorphism patching | mean-difference patching (male mean - female mean) at layers 9-10 | `nicheformer_probe.py` |
| CellPLM attention masking | zero W_ij for masked pairs, normalisers kept at unmasked values | `models/cellplm.py` |
| GRN simulator | native SERGIO-style steady-state simulator (SERGIO itself optional) | `exp4_controls/grn_sim.py` |

## C. Things that must be verified on Barkla before the pilot is frozen
1. Each checkpoint loads and reproduces its paper's benchmark (`scfm sanity-check`);
   fill `benchmark.expected` / `tolerance` in each `configs/models/*.yaml`.
2. Nicheformer context-token ids (`configs/models/nicheformer.yaml`) - taken from the
   tutorials, not from code.
3. CellPLM `20230926_85M` encoder type (Flowformer assumed for explicit attention;
   the adapter reports `enc_mod`).
4. NVIDIA driver CUDA version vs container PyTorch wheels.
5. Count of TFs passing selection in K562 (plan risk table: < 60 -> loosen to 60%
   knockdown, DoRothEA C, pool K562 + RPE1).

### A2 follow-up (open): matching does not yet neutralise the confound in small simulations
Small Gate 1 smoke run (300 genes, 20 regulators, CPU), after change matching:

| World | trained toy SAE | random twin | co-expression NMF |
|---|---|---|---|
| GRN (should detect) | 0/20 | 0/20 | **20/20** |
| copula (should not) | 0/20 | 1/20 | 0/20 |

The co-expression baseline still "detects" every regulator. Two causes:
1. residual imbalance: targets still change more than their matched non-targets
   (SMD 0.17 at 300 genes; the supply of equally changed non-targets is small);
2. the baseline's features are all the same signal (each gene's own expression
   times a loading), so when that one comparison is nominally significant
   (p < 0.05), BH passes all 256 features together: effectively one test per TF.
Next steps to decide on: check balance at full Gate 1 scale (1,000 genes) and on
K562; consider requiring |SMD| < 0.1 per TF (else drop the TF); or test the
target-vs-non-target contrast on residualised |d| (|d| regressed on own change).
The toy model's 0/20 at this scale is uninformative (64-d, 4 epochs, 4k cells);
the full Gate 1 (256-d, 6 layers, 50k cells) runs on Barkla via slurm/gate1.sbatch.
