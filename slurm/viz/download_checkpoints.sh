#!/bin/bash
# Pre-download model weights to fastscratch on a viz node (compute nodes run with
# HF_HUB_OFFLINE=1). Re-run safely: existing files are skipped.
#   bash slurm/viz/download_checkpoints.sh [uce|transcriptformer|geneformer|manual]
set -euo pipefail
module purge
module load apptainer/1.3.6
C=/mnt/fastscratch/users/$USER/scfm-interp/checkpoints
SIF=/mnt/fastscratch/users/$USER/scfm-interp/containers
mkdir -p "$C"/{uce,cellplm,scbert,nicheformer,transcriptformer,geneformer,scgpt}
what=${1:-all}

fetch() {  # url dest
  [[ -s "$2" ]] && { echo "have $2"; return; }
  wget -q --show-progress -c -O "$2.part" "$1" && mv "$2.part" "$2"
}

if [[ $what == all || $what == uce ]]; then
  # URLs from UCE/evaluate.py (figshare)
  fetch https://figshare.com/ndownloader/files/42706558 "$C/uce/species_chrom.csv"
  fetch https://figshare.com/ndownloader/files/42706555 "$C/uce/species_offsets.pkl"
  fetch https://figshare.com/ndownloader/files/42715213 "$C/uce/protein_embeddings.tar.gz"
  fetch https://figshare.com/ndownloader/files/42706585 "$C/uce/all_tokens.torch"
  [[ -d "$C/uce/protein_embeddings" ]] || tar -xzf "$C/uce/protein_embeddings.tar.gz" -C "$C/uce/"
  echo "UCE model weights: take the 4-layer and 33-layer URLs from UCE/evaluate.py lines ~80-90"
  echo "  (figshare_download calls for 4layer_model.torch and 33l_8ep_1024t_1280.torch) into $C/uce/"
fi
if [[ $what == all || $what == transcriptformer ]]; then
  apptainer exec --bind /mnt/fastscratch "$SIF/transcriptformer.sif" \
    transcriptformer download tf-sapiens --checkpoint-dir "$C/transcriptformer"
  apptainer exec --bind /mnt/fastscratch "$SIF/transcriptformer.sif" \
    transcriptformer download tf-metazoa --checkpoint-dir "$C/transcriptformer"
fi
if [[ $what == all || $what == geneformer ]]; then
  export HF_HOME=/mnt/fastscratch/users/$USER/scfm-interp/hf_cache
  apptainer exec --bind /mnt/fastscratch "$SIF/geneformer.sif" python - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download("ctheodoris/Geneformer", allow_patterns=["Geneformer-V2-316M/*", "geneformer/*gc104M*.pkl"],
                      local_dir="$C/geneformer")
print(p)
PY
  find "$C/geneformer" -name "*gc104M.pkl" -exec cp -n {} "$C/geneformer/" \;
fi
if [[ $what == all || $what == manual ]]; then
  cat <<TXT
Manual downloads (links require a browser / cloud-drive client):
  scGPT whole-human  -> $C/scgpt/whole_human/{args.json,vocab.json,best_model.pt}
                        Google Drive link in the scGPT README ("whole-human (recommended)")
  scBERT             -> $C/scbert/panglao_pretrain.pth  and gene2vec_16906.npy, panglao_10000.h5ad
                        Google Drive link in the scBERT README; then write the gene panel:
                        python -c "import anndata as a; open('$C/scbert/panglao_gene_panel.txt','w').write('\n'.join(a.read_h5ad('$C/scbert/panglao_10000.h5ad',backed='r').var_names))"
  CellPLM 20230926_85M -> $C/cellplm/{20230926_85M.config.json,20230926_85M.best.ckpt}  (Dropbox link in CellPLM README)
  Nicheformer        -> $C/nicheformer/{nicheformer.ckpt,model.h5ad,model_means/*.npy}   (release linked from the Nicheformer README)
gdown (pip) can fetch Google Drive folders from a viz node:  gdown --folder <url> -O <dir>
TXT
fi
