"""Port of the subset of ``ashr::ash`` used by scDist.

scDist calls ``ash(betahat, sebetahat)`` with all defaults, i.e.

* normal likelihood, mode 0,
* ``mixcompdist = "uniform"`` with a point mass at 0 (``pointmass = TRUE``),
* ``prior = "nullbiased"`` (Dirichlet weight ``nullweight = 10`` on the null),
* grid from ``autoselect.mixsd`` with ``gridmult = sqrt(2)``,
* mixture weights fit by mix-SQP (``eps = 1e-6``, ``numiter.em = 20``),

followed by ``get_post_sample(fit, nsamp)``.  Only that path is implemented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats

from ._mixsqp import MixSQPControl, mixsqp

SQRT2 = float(np.sqrt(2))


@dataclass
class UniMix:
    """Mixture of uniforms ``sum_k pi_k U(a_k, b_k)`` (ashr ``unimix``)."""

    pi: np.ndarray
    a: np.ndarray
    b: np.ndarray


def _log1mexp(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(-np.expm1(z))
        small = z < -np.log(2)
        out[small] = np.log1p(-np.exp(z[small]))
    return out


def autoselect_mixsd(x, s, mult=SQRT2):
    sigmaamin = np.min(s) / 10
    if np.all(x**2 <= s**2):
        sigmaamax = 8 * sigmaamin
    else:
        sigmaamax = 2 * np.sqrt(np.max(x**2 - s**2))
    if mult == 0:
        return np.array([0.0, sigmaamax / 2])
    npoint = int(np.ceil(np.log2(sigmaamax / sigmaamin) / np.log2(mult)))
    return mult ** np.arange(-npoint, 1, dtype=float) * sigmaamax


def log_comp_dens_conv(g: UniMix, x, s) -> np.ndarray:
    """k x n matrix of log densities of each component convolved with N(0, s^2)."""
    b = np.maximum(g.b, g.a)
    a = np.minimum(g.b, g.a)
    za = (x[None, :] - a[:, None]) / s[None, :]
    zb = (x[None, :] - b[:, None]) / s[None, :]
    lpa = special.log_ndtr(za)
    lpb = special.log_ndtr(zb)
    if np.nansum(lpa - lpb) < 0:
        lpa, lpb = lpb, lpa
    with np.errstate(divide="ignore", invalid="ignore"):
        out = lpa + _log1mexp(lpb - lpa) - np.log(b - a)[:, None]
    point = a == b
    if point.any():
        out[point] = stats.norm.logpdf(zb[point]) - np.log(s)[None, :]
    return out


def comp_postprob(g: UniMix, x, s) -> np.ndarray:
    with np.errstate(divide="ignore"):
        lpost = log_comp_dens_conv(g, x, s) + np.log(g.pi)[:, None]
    lpost = lpost - lpost.max(axis=0, keepdims=True)
    p = np.exp(lpost)
    return p / p.sum(axis=0, keepdims=True)


@dataclass
class AshFit:
    fitted_g: UniMix
    x: np.ndarray
    s: np.ndarray
    converged: bool

    def post_sample(self, nsamp: int, rng: np.random.Generator) -> np.ndarray:
        """``nsamp x n`` posterior draws (ashr ``post_sample.unimix``)."""
        return post_sample(self.fitted_g, self.x, self.s, nsamp, rng)


def ash(betahat, sebetahat, *, nullweight: float = 10.0, gridmult: float = SQRT2) -> AshFit:
    x = np.asarray(betahat, dtype=float)
    s = np.asarray(sebetahat, dtype=float)
    if s.ndim == 0:
        s = np.full_like(x, s)
    exclude = (s == 0) | ~np.isfinite(s) | np.isnan(x)

    mixsd = np.concatenate([[0.0], autoselect_mixsd(x[~exclude], s[~exclude], gridmult)])
    k = mixsd.size
    prior = np.ones(k)
    prior[0] = nullweight
    # unimix(pi, -mixsd, mixsd) followed by constrain_mix with grange = (-Inf, Inf)
    a, b = -mixsd, mixsd
    _, first = np.unique(np.column_stack([a, b]), axis=0, return_index=True)
    keep = np.sort(first)
    a, b, prior = a[keep], b[keep], prior[keep]
    k = a.size
    g = UniMix(pi=np.full(k, 1.0 / k), a=a, b=b)

    # estimate_mixprop
    llik = log_comp_dens_conv(g, x[~exclude], s[~exclude]).T  # n x k
    llik = llik - llik.max(axis=1, keepdims=True)
    lik = np.exp(llik)
    nonzero = (lik.max(axis=0) > 0) | (prior > 1)
    lik, pr, pi0 = lik[:, nonzero], prior[nonzero], g.pi[nonzero]

    # ashr::mixSQP: prior enters as pseudo-observations on the identity rows
    kk = pr.size
    A = np.vstack([np.eye(kk), lik])
    w = np.concatenate([pr - 1, np.ones(lik.shape[0])])
    A, w = A[w != 0], w[w != 0]
    if kk > 1:
        xhat, converged = mixsqp(A, w, pi0, MixSQPControl(eps=1e-6, numiter_em=20))
        pihat = np.maximum(xhat / xhat.sum(), 0)
    else:
        pihat, converged = np.ones(1), True
    pi = np.zeros(k)
    pi[nonzero] = pihat
    return AshFit(fitted_g=UniMix(pi=pi, a=a, b=b), x=x, s=s, converged=converged)


def post_sample(g: UniMix, x, s, nsamp: int, rng: np.random.Generator) -> np.ndarray:
    k, n = g.pi.size, x.size
    post = comp_postprob(g, x, s)  # k x n
    cdf = np.cumsum(post, axis=0)
    cdf /= cdf[-1]
    u = rng.random((nsamp, n))
    comp = np.empty((nsamp, n), dtype=int)
    for j in range(n):
        comp[:, j] = np.minimum(np.searchsorted(cdf[:, j], u[:, j], side="right"), k - 1)
    a = g.a[comp]
    b = g.b[comp]
    mean = np.broadcast_to(x, (nsamp, n))
    sd = np.broadcast_to(s, (nsamp, n))
    point = a == b
    out = np.empty((nsamp, n))
    out[point] = a[point]
    nz = ~point
    if nz.any():
        lo = (a[nz] - mean[nz]) / sd[nz]
        hi = (b[nz] - mean[nz]) / sd[nz]
        out[nz] = stats.truncnorm.rvs(lo, hi, loc=mean[nz], scale=sd[nz], random_state=rng)
    return out
