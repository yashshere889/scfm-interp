import numpy as np
import pandas as pd
import anndata as ad

from scfm_interp.data.genes import GeneIndex
from scfm_interp.data.ground_truth import load_trrust, load_dorothea, union, restrict
from scfm_interp.data.perturbseq import PerturbData, matched_controls, pseudobulk_de, select_tfs, CONTROL
from scfm_interp.data.spatial import neighbourhood_composition, shuffle_coords_within_type
from scfm_interp.data.annotations import pattern_families, annotation_degree
from scfm_interp.data.census import AnnDataSource, _stratified_quota
from scfm_interp.baselines import CoexpressionDictionary


def test_ground_truth_loaders(tmp_path):
    (tmp_path / "t.tsv").write_text("TP53\tCDKN1A\tActivation\t1\nTP53\tCDKN1A\tRepression\t2\nMYC\tCDK4\tActivation\t3\n")
    net = load_trrust(tmp_path / "t.tsv")
    assert net["TP53"]["CDKN1A"] == 0 and net["MYC"]["CDK4"] == 1
    pd.DataFrame({"source": ["TP53", "TP53"], "target": ["MDM2", "BAX"], "confidence": ["A", "D"],
                  "mor": [1, 1]}).to_csv(tmp_path / "d.csv", index=False)
    dor = load_dorothea(tmp_path / "d.csv")
    assert dor == {"TP53": {"MDM2": 1}}
    u = union(net, dor)
    assert set(u["TP53"]) == {"CDKN1A", "MDM2"}
    assert restrict(u, {"TP53", "MDM2"}) == {"TP53": {"MDM2": 1}}


def make_perturb(n_ctrl=400, n_kd=120, G=30, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.gamma(2, 2, G)
    X = rng.poisson(mu, size=(n_ctrl + n_kd, G)).astype(float)
    X[n_ctrl:, 0] = rng.poisson(mu[0] * 0.2, n_kd)   # TF g0 knocked down to 20%
    X[n_ctrl:, 1] = rng.poisson(mu[1] * 3.0, n_kd)   # target g1 up
    obs = pd.DataFrame({"gene": [CONTROL] * n_ctrl + ["G0"] * n_kd,
                        "gem_group": rng.integers(0, 3, n_ctrl + n_kd),
                        "UMI_count": X.sum(1)})
    a = ad.AnnData(X, obs=obs)
    a.var["gene_name"] = [f"G{i}" for i in range(G)]
    a.obs_names = [str(i) for i in range(len(obs))]
    return PerturbData(a)


def test_matched_controls_same_batch_and_depth():
    p = make_perturb()
    rng = np.random.default_rng(0)
    pert = p.cells_for("G0")
    ctrl = matched_controls(p, pert, rng)
    assert len(ctrl) == len(pert) and len(set(ctrl)) == len(ctrl)
    gb = p.obs["gem_group"].to_numpy()
    assert sorted(gb[ctrl]) == sorted(gb[pert])
    assert set(p.obs["gene"].iloc[ctrl]) == {CONTROL}


def test_de_and_tf_selection():
    p = make_perturb()
    rng = np.random.default_rng(0)
    pert = p.cells_for("G0")
    de = pseudobulk_de(p.X(pert), p.X(matched_controls(p, pert, rng)))
    assert de.loc[1, "de"] and de.loc[1, "logfc"] > 0 and de.loc[0, "logfc"] < 0
    sel = select_tfs(p, {"G0": {f"G{i}": 1 for i in range(1, 12)}, "G5": {"G1": 1}},
                     {f"G{i}" for i in range(30)}, rng)
    row = sel.set_index("tf").loc["G0"]
    assert row["passes"] and row["kd_ratio"] < 0.5
    assert not sel.set_index("tf").loc["G5", "passes"]


def test_spatial_helpers():
    rng = np.random.default_rng(0)
    coords = rng.random((200, 2))
    ct = rng.choice(["a", "b", "c"], 200)
    comp = neighbourhood_composition(coords, ct, k=10)
    assert np.allclose(comp.sum(1), 1)
    sh = shuffle_coords_within_type(coords, ct, rng)
    for t in "abc":
        assert sorted(map(tuple, sh[ct == t])) == sorted(map(tuple, coords[ct == t]))


def test_annotation_helpers_and_quota():
    fams = pattern_families(["RPL3", "RPS6", "MT-CO1", "HLA-A", "ACTB"])
    assert fams["FAM:ribosomal"] == {"RPL3", "RPS6"}
    deg = annotation_degree(fams)
    assert deg["RPL3"] == 1 and deg["ACTB"] == 0
    q = _stratified_quota(pd.Series({"a": 10, "b": 1000, "c": 1000}), 900)
    assert q["a"] == 10 and sum(q.values()) == 900


def test_anndata_source_holdout(tmp_path):
    genes = GeneIndex.synthetic(10)
    X = np.ones((20, 10))
    a = ad.AnnData(X, obs=pd.DataFrame({"holdout": [i % 4 == 0 for i in range(20)],
                                        "soma_joinid": np.arange(20)}, index=[str(i) for i in range(20)]))
    a.var_names = genes.ensembl
    a.write_h5ad(tmp_path / "part_00000.h5ad")
    tr = list(AnnDataSource([tmp_path / "part_00000.h5ad"], genes, batch_cells=4, split="train"))
    ho = list(AnnDataSource([tmp_path / "part_00000.h5ad"], genes, batch_cells=4, split="holdout"))
    assert sum(len(c[2]) for c in tr) == 15 and sum(len(c[2]) for c in ho) == 5
    assert (tr[0][1] == np.arange(10)).all()


def test_coexpression_dictionary():
    rng = np.random.default_rng(0)
    X = rng.poisson(2, size=(300, 20)).astype(float)
    d = CoexpressionDictionary("nmf", n_components=50, max_iter=50).fit(X, np.arange(20))
    assert d.n_components == 20 and d.capped
    f = d.gene_features(X[:5], np.arange(20), [0, 3])
    assert f.shape == (5, 2, 20)
    assert np.isnan(f[X[:5, 0] == 0, 0]).all()
