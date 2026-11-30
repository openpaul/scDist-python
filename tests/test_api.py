"""Unit tests of the public API (no R needed)."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scdist
from scdist import _core


@pytest.fixture(scope="module")
def sim():
    return scdist.sim_data(nct=3, N1=4, N2=4, G=60, J=40, random_state=7)


@pytest.fixture(scope="module")
def adata(sim):
    obs = sim["meta"].copy()
    obs.index = [f"cell{i}" for i in range(len(obs))]
    a = ad.AnnData(X=sim["Y"].astype(np.float32), obs=obs)
    a.var_names = [f"gene{i}" for i in range(a.n_vars)]
    a.layers["dense64"] = sim["Y"]
    return a


KW = dict(d=8, n_post=2000, n_mc=5000, random_state=0)


@pytest.fixture(scope="module")
def base(sim):
    return scdist.scdist_matrix(sim["Y"], sim["meta"], "response", "clusters", "patient", **KW)


def test_recovers_true_distance(sim):
    res = scdist.scdist_matrix(sim["Y"], sim["meta"], "response", "clusters", "patient", d=20, n_post=2000, n_mc=5000)
    # the simulated distances are large relative to noise; posterior median should be close
    np.testing.assert_allclose(res.results["dist"].to_numpy(), sim["D_true"], rtol=0.15, atol=1.0)


def test_anndata_roundtrip(adata, base, tmp_path):
    scdist.tl.scdist(
        adata, "response", "clusters", "patient", layer="dense64", key_added="sd", store_loadings=True, **KW
    )
    pd.testing.assert_frame_equal(adata.uns["sd"]["results"], base.results)
    assert adata.varm["sd_beta_hat"].shape == (adata.n_vars, 3)
    path = tmp_path / "x.h5ad"
    adata.write_h5ad(path)
    back = ad.read_h5ad(path)
    res = scdist.get_result(back, "sd")
    pd.testing.assert_frame_equal(res.results, base.results, check_dtype=False)
    for ct, v in base.vals.items():
        np.testing.assert_allclose(res.vals[ct].beta, v.beta)
        np.testing.assert_allclose(res.vals[ct].theta, v.theta)
        np.testing.assert_allclose(res.vals[ct].beta_hat, v.beta_hat)
        np.testing.assert_allclose(res.vals[ct].loadings, v.loadings)
    assert res.params["random_effects"] == ["patient"]
    assert list(res.gene_names[:2]) == ["gene0", "gene1"]


def test_h5ad_without_random_effects(adata, tmp_path):
    a = adata.copy()
    scdist.scdist(a, "response", "clusters", **KW)
    a.write_h5ad(tmp_path / "y.h5ad")
    back = ad.read_h5ad(tmp_path / "y.h5ad")
    res = scdist.get_result(back)
    assert res.params["random_effects"] == []
    assert all(v.theta is None for v in res.vals.values())


def test_copy_and_float32_X(adata, base):
    out = scdist.tl.scdist(adata, "response", "clusters", "patient", copy=True, **KW)
    assert out is not adata and "scdist" in out.uns
    # float32 input: same answer up to float32 rounding of the data
    np.testing.assert_allclose(out.uns["scdist"]["results"]["dist_sq_hat"], base.results["dist_sq_hat"], rtol=1e-4)


def test_sparse_equals_dense(sim, base):
    res = scdist.scdist_matrix(sparse.csr_matrix(sim["Y"]), sim["meta"], "response", "clusters", "patient", **KW)
    pd.testing.assert_frame_equal(res.results, base.results, rtol=1e-6)


@pytest.mark.parametrize("method", ["gram", "arpack"])
@pytest.mark.parametrize("rows", [300, 40])  # n > G and n < G (both Gram sides)
def test_fast_pca_matches_exact(sim, method, rows):
    Y = sim["Y"][:rows]
    V, S, sd = _core._pca(Y, 8, method="svd")
    for X in (Y, sparse.csr_matrix(Y)):
        V2, S2, sd2 = _core._pca(X, 8, method=method)
        np.testing.assert_allclose(sd2, sd, rtol=1e-8)
        np.testing.assert_allclose(V2, V, atol=1e-6)
        np.testing.assert_allclose(S2, S, atol=1e-5)


def test_polars_meta(sim, base):
    pl = pytest.importorskip("polars")
    m = sim["meta"]
    meta = pl.DataFrame(
        {
            "response": m["response"].to_numpy(),
            "patient": m["patient"].astype(str).tolist(),
            "clusters": m["clusters"].tolist(),
        }
    )
    res = scdist.scdist_matrix(sim["Y"], meta, "response", "clusters", "patient", **KW)
    pd.testing.assert_frame_equal(res.results, base.results)
    assert res.to_polars().shape[0] == 3


def test_dict_meta_and_integer_clusters(sim, base):
    m = sim["meta"]
    codes = {"a": 10, "b": 2, "c": 7}
    meta = {
        "response": m["response"].to_numpy(),
        "patient": m["patient"].astype(str).to_numpy(),
        "clusters": m["clusters"].map(codes).to_numpy(),
    }
    res = scdist.scdist_matrix(sim["Y"], meta, "response", "clusters", "patient", **KW)
    # integer labels sorted numerically (2, 7, 10), each keyed by its own label
    assert list(res.vals) == [2, 7, 10]
    assert list(res.results.index) == ["2", "7", "10"]
    for lab, ct in [(2, "b"), (7, "c"), (10, "a")]:
        np.testing.assert_allclose(res.vals[lab].beta, base.vals[ct].beta)


def test_categorical_condition_reference_level(sim):
    m = sim["meta"].copy()
    m["cond"] = np.where(m["response"] == 1, "ctrl", "stim")
    r1 = scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", "patient", **KW)
    r0 = scdist.scdist_matrix(sim["Y"], m, "response", "clusters", "patient", **KW)
    # "stim" (=response 0) vs reference "ctrl": effect sign flips, magnitude equal
    np.testing.assert_allclose(r1.vals["a"].beta, -r0.vals["a"].beta, rtol=1e-6)
    m["cond"] = pd.Categorical(m["cond"], categories=["stim", "ctrl"])
    r2 = scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", "patient", **KW)
    np.testing.assert_allclose(r2.vals["a"].beta, r0.vals["a"].beta, rtol=1e-6)


def test_min_cells_and_single_level(sim):
    m = sim["meta"].copy()
    m.loc[m.clusters == "b", "response"] = 1
    with pytest.warns(UserWarning, match="Skipping cluster b"):
        res = scdist.scdist_matrix(sim["Y"], m, "response", "clusters", "patient", min_cells=50, **KW)
    assert "b" in res.skipped and "b" not in res.results.index
    with pytest.warns(UserWarning, match="min_cells"):
        scdist.scdist_matrix(sim["Y"], m, "response", "clusters", min_cells=2, **KW)


def test_input_validation(sim):
    Y, m = sim["Y"], sim["meta"]
    with pytest.raises(KeyError, match="nope"):
        scdist.scdist_matrix(Y, m, "nope", "clusters", **KW)
    with pytest.raises(ValueError, match="rows"):
        scdist.scdist_matrix(Y[:10], m, "response", "clusters", **KW)
    with pytest.raises(ValueError, match="non-negative"):
        scdist.scdist_matrix(Y, m, "response", "clusters", weights=-np.ones(Y.shape[1]), **KW)
    m2 = m.copy()
    m2["dup"] = m2["response"] * 2.0
    with pytest.raises(ValueError, match="rank deficient"):
        scdist.scdist_matrix(Y, m2, ["response", "dup"], "clusters", **KW)
    m3 = m.copy().astype({"patient": object})
    m3.loc[0, "patient"] = None
    with pytest.raises(ValueError, match="missing"):
        scdist.scdist_matrix(Y, m3, "response", "clusters", "patient", **KW)


def test_weights_from_var_column(adata):
    a = adata.copy()
    a.var["w"] = np.linspace(0.5, 1.5, a.n_vars)
    scdist.scdist(a, "response", "clusters", "patient", weights="w", **KW)
    r = scdist.scdist_matrix(a.X, a.obs, "response", "clusters", "patient", weights=a.var["w"].to_numpy(), **KW)
    pd.testing.assert_frame_equal(a.uns["scdist"]["results"], r.results)


def test_reproducible_and_seed_dependent(sim):
    r1 = scdist.scdist_matrix(sim["Y"], sim["meta"], "response", "clusters", **KW)
    r2 = scdist.scdist_matrix(sim["Y"], sim["meta"], "response", "clusters", **KW)
    pd.testing.assert_frame_equal(r1.results, r2.results)
    r3 = scdist.scdist_matrix(sim["Y"], sim["meta"], "response", "clusters", **{**KW, "random_state": 1})
    assert not np.allclose(r1.results["ci_high"], r3.results["ci_high"])


def test_dist_sq_se_formulas(base):
    v = base.vals["a"]
    b, s = v.beta, v.beta_sd
    var = np.sum(4 * (b**2 - s**2) * s**2 + 2 * s**4)
    if var >= 0:
        np.testing.assert_allclose(v.dist_sq_se**2, var)
    else:
        assert np.isnan(v.dist_sq_se)
    np.testing.assert_allclose(v.dist_sq_se_r**2, max(np.sum(4 * (b**2 - s**2) * s**2 + 2 * s**2), 0))


def test_plots(adata, base):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    a = adata.copy()
    scdist.scdist(a, "response", "clusters", "patient", **KW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for obj in (base, a):
            scdist.pl.dist_plot(obj)
            scdist.pl.fdr_dist_plot(obj)
            scdist.pl.plot_betas(obj, "a")
            scdist.pl.dist_genes(obj, "a", num_genes=3)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_nonfinite_values_give_clear_error(sim, as_sparse):
    Y = sim["Y"].copy()
    Y[:, [3, 7]] = np.nan  # e.g. Pearson residuals of genes with zero counts
    Y[0, 9] = np.inf
    X = sparse.csr_matrix(Y) if as_sparse else Y
    genes = [f"gene{i}" for i in range(Y.shape[1])]
    with pytest.raises(ValueError, match=r"3 gene\(s\): gene3, gene7, gene9.*filter_genes"):
        scdist.scdist_matrix(X, sim["meta"], "response", "clusters", gene_names=genes, **KW)


def _three_level_meta(sim):
    m = sim["meta"].copy()
    pat = m["patient"].astype(str).astype(int)
    m["disease"] = np.select([pat <= 3, pat <= 5], ["healthy", "mild"], "severe")
    return m


def test_multilevel_condition_raises(sim):
    m = _three_level_meta(sim)
    with pytest.raises(ValueError, match=r"has 3 levels .*compares two groups.*isin"):
        scdist.scdist_matrix(sim["Y"], m, "disease", "clusters", "patient", **KW)
    # subsetting to two levels works, even if the Categorical keeps the unused category
    m["disease"] = pd.Categorical(m["disease"], categories=["healthy", "mild", "severe"])
    keep = m["disease"].isin(["healthy", "severe"]).to_numpy()
    res = scdist.scdist_matrix(sim["Y"][keep], m[keep], "disease", "clusters", "patient", **KW)
    assert set(res.results["contrast"]) == {"severe vs healthy"}
    assert res.params["contrast"] == "severe vs healthy"


def test_two_level_and_numeric_condition_do_not_warn(sim):
    m = sim["meta"].copy()
    m["cond"] = np.where(m["response"] == 1, "ctrl", "stim")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r1 = scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", "patient", **KW)
        r2 = scdist.scdist_matrix(sim["Y"], m, "response", "clusters", "patient", **KW)
    assert set(r1.results["contrast"]) == {"stim vs ctrl"}
    assert set(r2.results["contrast"]) == {"response (per unit)"}


def test_to_obs(adata):
    a = adata.copy()
    a.obs.loc[a.obs["clusters"] == "c", "response"] = 1  # cluster c gets skipped
    with pytest.warns(UserWarning, match="Skipping cluster c"):
        scdist.scdist(a, "response", "clusters", "patient", **KW)
    names = scdist.to_obs(a, columns=["dist", "fdr", "contrast"])
    assert names == ["scdist_dist", "scdist_fdr", "scdist_contrast"]
    res = a.uns["scdist"]["results"]
    for ct in ("a", "b"):
        cells = a.obs["clusters"] == ct
        assert np.all(a.obs.loc[cells, "scdist_dist"] == res.loc[ct, "dist"])
    assert a.obs.loc[a.obs["clusters"] == "c", "scdist_dist"].isna().all()
    assert a.obs["scdist_dist"].dtype == float
    with pytest.raises(KeyError, match="nope"):
        scdist.to_obs(a, columns="nope")


def test_reference_argument(sim, adata):
    m = sim["meta"].copy()
    m["cond"] = np.where(m["response"] == 1, "ctrl", "stim")
    base = scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", "patient", **KW)  # alphabetical: ctrl is reference
    flipped = scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", "patient", reference="stim", **KW)
    assert set(flipped.results["contrast"]) == {"ctrl vs stim"}
    assert flipped.params["reference"] == "stim"
    np.testing.assert_allclose(flipped.vals["a"].beta, -base.vals["a"].beta, rtol=1e-6)
    np.testing.assert_allclose(flipped.results["dist_sq_hat"], base.results["dist_sq_hat"], rtol=1e-6)
    # reference overrides the Categorical order
    m["cond"] = pd.Categorical(m["cond"], categories=["stim", "ctrl"])
    r = scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", "patient", reference="ctrl", **KW)
    pd.testing.assert_frame_equal(r.results, base.results)
    # numeric 0/1 condition: reference=1 flips the sign of the per-unit effect
    num = scdist.scdist_matrix(sim["Y"], m, "response", "clusters", "patient", **KW)
    r1 = scdist.scdist_matrix(sim["Y"], m, "response", "clusters", "patient", reference=1, **KW)
    assert set(r1.results["contrast"]) == {"0 vs 1"}
    np.testing.assert_allclose(r1.vals["a"].beta, -num.vals["a"].beta, rtol=1e-6)
    with pytest.raises(ValueError, match="'nope' is not a level of 'cond'"):
        scdist.scdist_matrix(sim["Y"], m, "cond", "clusters", reference="nope", **KW)
    a = adata.copy()
    scdist.scdist(a, "response", "clusters", "patient", reference=0, **KW)
    assert a.uns["scdist"]["params"]["contrast"] == "1 vs 0"
