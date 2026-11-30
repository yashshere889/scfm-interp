# Storage budget

The plan estimated 2-5 TB of activation caches. Barkla gives each user ~5 TB in
total (§5.2.2): scratch 2 TB, fastscratch 500 GB, data 2.5 TB (read-only from compute
nodes). With the plan's own layer rule the caches fit on scratch:

10M tokens x d x 2 bytes (float16) per cached layer:

| Model | d | Cached layers | Size |
|---|---|---|---|
| UCE 4-layer | 1280 | 4 (all) | ~102 GB |
| UCE 33-layer | 1280 | ~4 (early, mid, late, probe-best) | ~102 GB |
| CellPLM | enc_hid (~1024) | all (cell tokens: <= 2M per layer) | ~4 GB x layers |
| scBERT | 200 | 6 (all) | ~24 GB |
| Nicheformer | 512 | 12 (all) | ~123 GB |
| TF-Sapiens | embed_dim (config) | ~4 | ~41 GB per 1024 d per layer |
| TF-Metazoa | embed_dim (config) | ~4 | as above |
| Geneformer V2-316M | 1152 | ~4 | ~92 GB |
| scGPT | 512 | ~4 | ~41 GB |

Total ~0.7-0.9 TB on scratch, plus raw data (Census sample, Perturb-seq subset).
SAE training never stores its 100M tokens: they are streamed through a shuffle
buffer. Random-initialisation twins need no caches (Experiment 2 runs on live
activations).

`storage_budget_gb` in `configs/project.yaml` (scratch 1800, fastscratch 450) is
checked before every cache write (`paths.check_budget`). If more space is needed,
Research IT rents Lustre scratch at GBP 50/TB/year (§5.2).
