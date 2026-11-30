"""scVI baseline with a linear decoder (LDVAE, Svensson et al. 2020).

A linearly decoded scVI model makes "gene-level effects read from its decoder"
explicit: the decoder loading matrix B (genes x latent) maps each latent
dimension to genes. Gene-level feature activation: a[c, g, f] = z[c, f] * B[g, f]
for expressed genes. Trained on the same cells as the SAEs (scvi-tools, in the
analysis container).
"""

from __future__ import annotations

import numpy as np


class LDVAEBaseline:
    def __init__(self, n_latent: int = 64, max_epochs: int = 50, seed: int = 0):
        self.n_latent, self.max_epochs, self.seed = n_latent, max_epochs, seed
        self.model = None

    def fit(self, adata, batch_key: str | None = None) -> "LDVAEBaseline":
        import scvi  # type: ignore

        scvi.settings.seed = self.seed
        scvi.model.LinearSCVI.setup_anndata(adata, batch_key=batch_key)
        self.model = scvi.model.LinearSCVI(adata, n_latent=self.n_latent)
        self.model.train(max_epochs=self.max_epochs)
        self.loadings = self.model.get_loadings().to_numpy()      # (genes, latent)
        self.var_names = np.asarray(adata.var_names)
        return self

    @property
    def n_features(self) -> int:
        return self.n_latent

    def gene_features(self, adata_cells, var_gene_idx, genes_of_interest, gene_idx_of_var) -> np.ndarray:
        z = self.model.get_latent_representation(adata_cells)    # (cells, latent)
        X = adata_cells.X.toarray() if hasattr(adata_cells.X, "toarray") else np.asarray(adata_cells.X)
        col_of = {int(g): j for j, g in enumerate(gene_idx_of_var) if g >= 0}
        out = np.full((z.shape[0], len(genes_of_interest), self.n_latent), np.nan, np.float32)
        for k, g in enumerate(genes_of_interest):
            j = col_of.get(int(g))
            if j is None:
                continue
            vals = z * self.loadings[j][None, :]
            vals[X[:, j] == 0] = np.nan
            out[:, k] = vals
        return out
