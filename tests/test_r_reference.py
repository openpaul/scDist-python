"""Compare the Python port against outputs of the upstream R code.

The references in ``tests/data/*.json`` are produced by
``tests/generate_reference.py`` (pixi + R).  Tests marked ``r`` re-run R live.

Tolerances
----------
* Deterministic quantities (PCA, per-PC coefficients, standard errors,
  Satterthwaite df, variance parameters, ash mixture weights) are compared
  tightly.  The residual differences come from lme4's optimiser stopping
  slightly before the REML optimum (we check our deviance is never worse) and
  from lmerTest's finite-difference derivatives.
* Stochastic quantities (posterior quantiles of D, Monte-Carlo p-values) are
  compared with tolerances derived from their Monte-Carlo error.
"""

from __future__ import annotations

import functools
import tempfile
from pathlib import Path

import numpy as np
import pytest
from r_bridge import SCENARIOS, load_reference, make_dataset, pixi_executable, run_r, scenario_meta, scenario_weights

from scdist import scdist_matrix

N_POST = 200_000
N_MC = 1_000_000


def _arr(x):
    return np.atleast_1d(np.asarray(x, dtype=float))


@functools.cache
def _python(name: str, n_post: int = N_POST, n_mc: int = N_MC, seed: int = 0):
    sc = SCENARIOS[name]
    Y, meta = make_dataset(sc.dataset)
    meta = scenario_meta(sc, meta)
    with pytest.warns(UserWarning) if name == "edge" else _nullcontext():
        return scdist_matrix(
            Y,
            meta,
            sc.fixed,
            sc.clusters,
            sc.random or None,
            d=sc.d,
            truncate=sc.truncate,
            min_cells=sc.min_cells,
            weights=scenario_weights(Y.shape[1]) if sc.weights else None,
            n_post=n_post,
            n_mc=n_mc,
            random_state=seed,
            keep_scores=True,
        )


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# rtol for deterministic per-PC statistics
DET_RTOL = {
    "re_basic": 5e-6,
    "lm_basic": 1e-10,
    "re_weights": 1e-5,
    "re_irlba": 1e-5,
    # lme4 stops early on some PCs (e.g. theta = 1.2e-4 where the optimum is 0);
    # test_reml_optimum_not_worse_than_r checks that our fit is the better one
    "two_re_covariate": 1e-3,
    "edge": 2e-5,
}

ALL = list(SCENARIOS)


@pytest.mark.parametrize("name", ALL)
def test_same_clusters(name):
    ref = load_reference(name)
    py = _python(name)
    assert [str(c) for c in py.vals] == [str(c) for c in np.atleast_1d(ref["vals_names"])]
    assert list(py.results.index) == list(np.atleast_1d(ref["results"]["cluster"]))


@pytest.mark.parametrize("name", ALL)
def test_pca(name):
    ref, py = load_reference(name), _python(name)
    atol = 1e-6 if SCENARIOS[name].pca == "irlba" else 1e-9
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        Lr = np.asarray(rv["loadings"], dtype=float)
        sign = np.sign(np.sum(Lr * pv.loadings, axis=0))
        np.testing.assert_allclose(pv.loadings * sign, Lr, atol=atol)
        np.testing.assert_allclose(pv.lam, _arr(rv["lambda"]), rtol=1e-9)


@pytest.mark.parametrize("name", ALL)
def test_per_pc_statistics(name):
    ref, py = load_reference(name), _python(name)
    rtol = DET_RTOL[name]
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        sign = np.sign(np.sum(np.asarray(rv["loadings"]) * pv.loadings, axis=0))
        scale = np.max(np.abs(_arr(rv["beta"])))
        np.testing.assert_allclose(pv.beta * sign, _arr(rv["beta"]), rtol=rtol, atol=rtol * scale)
        np.testing.assert_allclose(pv.beta_sd, _arr(rv["beta_sd"]), rtol=rtol)
        np.testing.assert_allclose(pv.dfs, _arr(rv["dfs"]), rtol=rtol)
        np.testing.assert_allclose(pv.W, rv["W"], rtol=rtol)
        D_scale = np.sum(_arr(rv["beta"]) ** 2)
        np.testing.assert_allclose(pv.dist_sq_hat, rv["D_hat"], rtol=rtol, atol=rtol * D_scale)
        # R's (buggy) standard error formula is reproduced as dist_sq_se_r
        np.testing.assert_allclose(pv.dist_sq_se_r, rv["D_se"], rtol=rtol, atol=rtol * np.sqrt(D_scale))
        np.testing.assert_allclose(pv.beta_hat, _arr(rv["beta_hat"]), atol=10 * rtol * scale)


@pytest.mark.parametrize("name", [n for n in ALL if SCENARIOS[n].random])
def test_variance_parameters(name):
    ref, py = load_reference(name), _python(name)
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        theta_r = np.asarray(rv["theta"], dtype=float).reshape(pv.theta.shape)
        np.testing.assert_allclose(pv.theta, theta_r, atol=50 * DET_RTOL[name])
        np.testing.assert_allclose(pv.sigma, _arr(rv["sigma"]), rtol=DET_RTOL[name])


@pytest.mark.parametrize("name", [n for n in ALL if SCENARIOS[n].random])
def test_reml_optimum_not_worse_than_r(name):
    """Remaining theta differences are lme4 stopping early: our REML deviance is never higher."""
    from scdist._core import _design_matrix, _get_column
    from scdist._lmm import RandomInterceptLMM

    sc = SCENARIOS[name]
    ref, py = load_reference(name), _python(name)
    _, meta = make_dataset(sc.dataset)
    meta = scenario_meta(sc, meta)
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        X, _ = _design_matrix([(f, _get_column(meta, f)) for f in sc.fixed], pv.obs_idx)
        model = RandomInterceptLMM(X, [meta[g].to_numpy()[pv.obs_idx] for g in sc.random])
        theta_r = np.asarray(rv["theta"], dtype=float).reshape(pv.theta.shape)
        for k in range(pv.theta.shape[0]):
            y = pv.scores[:, k]
            assert model.reml_profiled(pv.theta[k], y) <= model.reml_profiled(theta_r[k], y) + 1e-9


@pytest.mark.parametrize("name", ALL)
def test_ash_fit(name):
    ref, py = load_reference(name), _python(name)
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        np.testing.assert_allclose(pv.ash_b, _arr(rv["ash_b"]), rtol=10 * DET_RTOL[name])
        np.testing.assert_allclose(pv.ash_pi, _arr(rv["ash_pi"]), atol=1e-5)


def _quantile_tol(width):
    # ~ 5 combined Monte-Carlo standard errors for 2e5 draws, plus slack
    return 0.015 * width + 2e-3


@pytest.mark.parametrize("name", ALL)
def test_posterior_distance(name):
    ref, py = load_reference(name), _python(name)
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        width = rv["ref_D_ub"] - rv["ref_D_lb"]
        tol = _quantile_tol(width)
        assert abs(pv.dist_post_med - rv["ref_D_med"]) <= tol
        assert abs(pv.dist_post_lb - rv["ref_D_lb"]) <= tol
        assert abs(pv.dist_post_ub - rv["ref_D_ub"]) <= tol


@pytest.mark.parametrize("name", ALL)
def test_pvalue(name):
    ref, py = load_reference(name), _python(name)
    for ct, rv in ref["clusters"].items():
        p_ref = rv["ref_p_sum"]
        se = np.sqrt(2 * p_ref * (1 - p_ref) / N_MC)
        assert abs(py.vals[ct].p_sum - p_ref) <= 6 * se + 3e-6


@pytest.mark.parametrize("name", ALL)
def test_default_run_matches_upstream_results(name):
    """Default settings (1e4 posterior / 1e5 MC draws, as in R) vs R's table."""
    ref = load_reference(name)
    py = _python(name, n_post=10_000, n_mc=100_000, seed=123)
    res = ref["results"]
    for i, ct in enumerate(np.atleast_1d(res["cluster"])):
        row = py.results.loc[ct]
        lo, hi = _arr(res["ci_low"])[i], _arr(res["ci_high"])[i]
        tol = 0.06 * (hi - lo) + 5e-3
        assert abs(row["dist"] - _arr(res["dist"])[i]) <= tol
        assert abs(row["ci_low"] - lo) <= tol
        assert abs(row["ci_high"] - hi) <= tol
        p = _arr(res["pval"])[i]
        assert abs(row["pval"] - p) <= 6 * np.sqrt(2 * max(p, 1e-4) * (1 - p) / 100_000) + 2e-5


def test_edge_skips():
    py = _python("edge")
    assert set(py.skipped) == {"tiny", "mono"}


@pytest.mark.r
@pytest.mark.skipif(pixi_executable() is None, reason="pixi not available")
@pytest.mark.parametrize("name", ["re_basic", "two_re_covariate"])
def test_live_r(name):
    """Re-run R now and compare the deterministic outputs (guards fixture drift)."""
    with tempfile.TemporaryDirectory() as tmp:
        ref = run_r(SCENARIOS[name], Path(tmp), n_post_ref=1000, n_mc_ref=1000)
    py = _python(name)
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        sign = np.sign(np.sum(np.asarray(rv["loadings"]) * pv.loadings, axis=0))
        np.testing.assert_allclose(pv.beta * sign, _arr(rv["beta"]), rtol=DET_RTOL[name], atol=1e-6)
        np.testing.assert_allclose(pv.dfs, _arr(rv["dfs"]), rtol=DET_RTOL[name])
