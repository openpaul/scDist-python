"""Unit tests of the numerical building blocks."""

from __future__ import annotations

import numpy as np
import pytest

from scdist import _ash, _lmm, _mixsqp, _numderiv


def test_numderiv_hessian_jacobian():
    f = lambda x: np.exp(x[0]) * np.sin(x[1]) + x[0] ** 2 * x[1]  # noqa: E731
    x = np.array([0.3, 1.1])
    H = _numderiv.hessian(f, x)
    a, b = x
    H_true = np.array(
        [[np.exp(a) * np.sin(b) + 2 * b, np.exp(a) * np.cos(b) + 2 * a],
         [np.exp(a) * np.cos(b) + 2 * a, -np.exp(a) * np.sin(b)]]
    )
    np.testing.assert_allclose(H, H_true, rtol=1e-7)
    g = lambda x: np.array([x[0] * x[1], np.cos(x[0]), x[1] ** 3])  # noqa: E731
    J = _numderiv.jacobian(g, np.array([0.0, 2.0]))  # 0 triggers the eps step rule
    np.testing.assert_allclose(J, [[2.0, 0.0], [0.0, 0.0], [0.0, 12.0]], atol=1e-9)


def test_mixsqp_kkt():
    rng = np.random.default_rng(0)
    L = rng.random((200, 12)) ** 3
    x, conv = _mixsqp.mixsqp(L, control=_mixsqp.MixSQPControl(eps=0.0, tol_svd=0.0))
    assert conv
    np.testing.assert_allclose(x.sum(), 1)
    # KKT: gradient of mean log-lik is <= 1 everywhere and = 1 on the support
    grad = (L / (L @ x)[:, None]).mean(axis=0)
    assert np.all(grad <= 1 + 1e-6)
    np.testing.assert_allclose(grad[x > 1e-6], 1, atol=1e-6)


def test_ash_null_and_signal():
    rng = np.random.default_rng(1)
    s = np.full(50, 1.0)
    fit = _ash.ash(rng.normal(size=50), s)
    assert fit.fitted_g.pi[0] > 0.5  # mostly null
    beta = np.r_[np.full(10, 8.0), np.zeros(40)]
    fit2 = _ash.ash(beta + rng.normal(size=50), s)
    post = fit2.post_sample(4000, rng)
    assert post.shape == (4000, 50)
    np.testing.assert_allclose(post[:, :10].mean(), 8.0, atol=0.5)
    assert np.mean(post[:, 10:] == 0) > 0.5


def test_ash_posterior_moments_match_exact():
    """Posterior mean from sampling equals the closed-form truncated-normal mixture mean."""
    from scipy import stats

    rng = np.random.default_rng(3)
    x = np.array([2.5, -0.3, 0.0, 4.0])
    s = np.array([1.0, 0.5, 2.0, 0.7])
    fit = _ash.ash(x, s)
    g = fit.fitted_g
    pp = _ash.comp_postprob(g, x, s)
    mean = np.zeros_like(x)
    for k in range(g.pi.size):
        if g.a[k] == g.b[k]:
            m = np.full_like(x, g.a[k])
        else:
            lo, hi = (g.a[k] - x) / s, (g.b[k] - x) / s
            m = stats.truncnorm.mean(lo, hi, loc=x, scale=s)
        mean += pp[k] * m
    draws = fit.post_sample(400_000, rng)
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.01)


def test_lmm_reduces_to_ols_when_no_group_variance():
    rng = np.random.default_rng(2)
    n = 120
    X = np.column_stack([np.ones(n), rng.integers(0, 2, n)])
    g = np.repeat(np.arange(12), 10)
    y = X @ [1.0, 0.5] + rng.normal(size=n)
    fit = _lmm.RandomInterceptLMM(X, [g]).fit(y)
    ols = _lmm.ols(X, y[:, None])[0]
    if fit.theta[0] == 0:
        np.testing.assert_allclose(fit.estimate, ols.estimate, rtol=1e-10)
        np.testing.assert_allclose(fit.std_error, ols.std_error, rtol=1e-6)


def test_lmm_balanced_design_df():
    """Balanced nested design with condition at patient level: Satterthwaite df = #patients - 2."""
    rng = np.random.default_rng(5)
    n_pat, J = 10, 30
    g = np.repeat(np.arange(n_pat), J)
    cond = (np.arange(n_pat) % 2)[g]
    X = np.column_stack([np.ones(n_pat * J), cond])
    y = 0.3 * cond + rng.normal(0, 1.0, n_pat)[g] + rng.normal(size=n_pat * J)
    fit = _lmm.RandomInterceptLMM(X, [g]).fit(y)
    assert fit.theta[0] > 0.1
    np.testing.assert_allclose(fit.df, n_pat - 2, rtol=1e-4)


@pytest.mark.parametrize("nf", [1, 2])
def test_lmm_theta_optimum(nf):
    rng = np.random.default_rng(nf)
    n = 300
    groups = [rng.integers(0, 8, n) for _ in range(nf)]
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [0.0, 1.0] + sum(rng.normal(0, 1, 8)[gg] for gg in groups) + rng.normal(size=n)
    m = _lmm.RandomInterceptLMM(X, groups)
    th = m.fit_theta(y)
    f0 = m.reml_profiled(th, y)
    for _ in range(20):
        t = np.clip(th + rng.normal(0, 1e-3, nf), 0, None)
        assert m.reml_profiled(t, y) >= f0 - 1e-10
