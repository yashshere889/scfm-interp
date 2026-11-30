#!/bin/bash
# Ground truth, annotation sets, orthologs and covariates -> scratch (viz node).
# Every source is a public release; versions are recorded in raw/SOURCES.txt.
set -euo pipefail
R=/mnt/scratch/users/$USER/scfm-interp/raw
mkdir -p "$R"/{ground_truth/chip_atlas,annotations,orthologs,perturbseq,spatial}
log() { echo "$(date -Is) $*" | tee -a "$R/SOURCES.txt"; }
fetch() { [[ -s "$2" ]] && return; wget -q -c -O "$2.part" "$1" && mv "$2.part" "$2" && log "$1 -> $2"; }

fetch https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv "$R/ground_truth/trrust_rawdata.human.tsv"
fetch https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt "$R/annotations/hgnc_complete_set.txt"
cat <<TXT
Remaining files (fill in / fetch on this viz node; record versions in $R/SOURCES.txt):
  DoRothEA A-E     : decoupler/OmniPath export ->  $R/ground_truth/dorothea_hs_ABCDE.csv
                     python -c "import decoupler as dc; dc.get_dorothea(organism='human', levels=list('ABCDE')).to_csv('$R/ground_truth/dorothea_hs_ABCDE.csv', index=False)"
  ChIP-Atlas       : per-TF 'Target Genes' TSVs (hg38, +-1kb) -> $R/ground_truth/chip_atlas/<TF>.1k.tsv
                     https://chip-atlas.org/target_genes  (one file per selected TF)
  GO / Reactome    : MSigDB C5 GO and C2 CP:Reactome symbol GMTs -> $R/annotations/
  Gene length / GC : Ensembl BioMart (Gene stable ID, Transcript length (including UTRs and CDS),
                     Gene % GC content) -> $R/annotations/ensembl_gene_length_gc.tsv
  Orthologs        : BioMart human genes with Mouse gene stable ID + Mouse homology type
                     -> $R/orthologs/human_mouse_biomart.tsv
  Perturb-seq      : Replogle 2022 K562 genome-wide + RPE1 raw single-cell h5ad (Figshare+);
                     then: bash slurm/viz/prepare_perturbseq.sh
  Spatial held-out : 2-3 MERFISH/Xenium sections not in SpatialCorpus-110M / CellPLM training
                     -> $R/spatial/, and list them under spatial.datasets in configs/pipeline.yaml
TXT
