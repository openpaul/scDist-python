"""Port of the mix-SQP solver (R package ``mixsqp`` 0.3-54, Kim et al. 2020).

Solves  min_x  -sum_j w_j log((L x)_j + eps)  s.t. x >= 0  (sum(x) = 1 at the
optimum), the convex problem used by ``ashr`` to fit mixture proportions.
The control flow (EM warm start, EM step inside every SQP iteration, active-set
QP sub-problem, backtracking line search, low-rank SVD approximation of L) is
kept identical to the C++ reference so that solutions agree with R to the
solver tolerance.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import linalg


@dataclass
class MixSQPControl:
    normalize_rows: bool = True
    tol_svd: float = 1e-6
    convtol_sqp: float = 1e-8
    convtol_activeset: float = 1e-10
    zero_threshold_solution: float = 1e-8
    zero_threshold_searchdir: float = 1e-14
    suffdecr_linesearch: float = 0.01
    stepsizereduce: float = 0.75
    minstepsize: float = 1e-8
    identity_contrib_increase: float = 10.0
    eps: float = 1e-8
    maxiter_sqp: int = 1000
    maxiter_activeset: int | None = None
    numiter_em: int = 10


def _objective(L, w, x, z, e):
    u = L @ x + e
    if u.min() <= 0:
        raise FloatingPointError("mixsqp: objective is -Inf")
    return -np.sum(w * (z + np.log(u)))


def _em_update(L, w, x):
    e = 1e-15
    P = L * (x + e)
    P = P / P.max(axis=1, keepdims=True)
    P = P + e
    P = P / P.sum(axis=1, keepdims=True)
    return P.T @ w


def _grad_hess(L, w, x, e):
    u = L @ x + e
    g = -(L.T @ (w / u))
    Z = L * (np.sqrt(w) / u)[:, None]
    H = Z.T @ Z
    return g, H


def _feasible_stepsize(x, p):
    idx = np.flatnonzero(p < 0)
    a, j = 1.0, -1
    if idx.size:
        t = -x[idx] / p[idx]
        jj = int(np.argmin(t))
        if t[jj] < 1:
            a = float(t[jj])
        j = int(idx[jj])
    return j, a


def _activeset_searchdir(H, y, ainc):
    a0, amax = 1e-15, 1e15
    n = y.size
    dmin = H.diagonal().min() if n else 0.0
    a = 0.0 if dmin > a0 else a0 - dmin
    eye = np.eye(n)
    while True:
        B = H + a * eye
        try:
            # Solve with the Cholesky factor (as the C++ reference does).  H is
            # often numerically rank-deficient; a general LU solve on B can hit
            # an exact zero pivot even when Cholesky succeeds, depending on the
            # BLAS kernels (seen on x86 OpenBLAS but not on ARM).
            return linalg.cho_solve(linalg.cho_factor(B, lower=True, check_finite=False), -y, check_finite=False)
        except np.linalg.LinAlgError:
            if a * ainc > amax:
                break
            a = a0 if a <= 0 else a * ainc
    return np.linalg.lstsq(B, -y, rcond=None)[0]


def _activesetqp(H, g, y, maxiter, zerosearchdir, tol, ainc):
    m = g.size
    t = y > 0
    it = 0
    for it in range(maxiter):
        i = np.flatnonzero(t)
        j = np.flatnonzero(~t)
        y[j] = 0
        Hs = H[np.ix_(i, i)]
        b = g.copy()
        b[i] += Hs @ y[i]
        p = np.zeros(m)
        p[i] = _activeset_searchdir(Hs, b[i], ainc)
        if np.max(np.abs(p), initial=0.0) <= zerosearchdir:
            b = g + H @ y
            if j.size == 0 or b[j].min() >= -tol:
                it += 1
                break
            k = j[int(np.argmin(b[j]))]
            t[k] = True
        else:
            k, a = _feasible_stepsize(y, p)
            add = k >= 0 and a < 1 and i.size > 1
            y += a * p
            y[y < 0] = 0
            if add:
                t[k] = False
                y[k] = 0
    else:
        it = maxiter
    return it


def _line_search(f, L, w, z, g, x, y, e, suffdecr, beta, amin):
    p = y - x
    _, afeas = _feasible_stepsize(x, p)
    if afeas <= amin:
        return afeas * y + (1 - afeas) * x
    a = min(1.0, afeas)
    while True:
        xnew = a * y + (1 - a) * x
        fnew = _objective(L, w, xnew, z, e)
        if xnew.min() >= 0 and (fnew + xnew.sum() <= f + x.sum() + suffdecr * a * np.dot(y - x, g + 1)):
            return xnew
        if a * beta < amin:
            a = amin
            xnew = a * y + (1 - a) * x
            if xnew.min() < 0:
                xnew = x.copy()
            return xnew
        a *= beta


def _tsvd(X, tol):
    """Truncated SVD approximation as in mixsqp:::tsvd (exact SVD here)."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = np.flatnonzero(s > tol)
    if keep.size < 2:
        keep = np.arange(2)
    sq = np.sqrt(s[keep])
    return U[:, keep] * sq, Vt[keep].T * sq


def mixsqp(L, w=None, x0=None, control: MixSQPControl | None = None):
    """Return ``(x, converged)`` exactly like ``mixsqp::mixsqp(L, w, x0)``."""
    ctl = control or MixSQPControl()
    L = np.asarray(L, dtype=float)
    n, m = L.shape
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    x0 = np.ones(m) if x0 is None else np.asarray(x0, dtype=float)
    x0 = x0 / x0.sum()
    maxiter_as = ctl.maxiter_activeset or min(20, m + 1)

    nonzero = np.flatnonzero(L.max(axis=0) > 0)
    if m == 1 or nonzero.size == 1:
        x = np.zeros(m)
        x[nonzero] = 1
        return x, False
    m0 = m
    if nonzero.size < m:
        L = L[:, nonzero]
        x0 = x0[nonzero] / x0[nonzero].sum()
        m = nonzero.size

    if ctl.normalize_rows:
        zmax = L.max(axis=1)
        L = L / zmax[:, None]
        z = np.log(zmax)
    else:
        z = np.zeros(n)

    if ctl.tol_svd > 0 and m > 4:
        U, V = _tsvd(L, ctl.tol_svd)
        if U.shape[1] < m:
            L = U @ V.T

    eps = np.full(n, ctl.eps - min(0.0, L.min()))
    x = x0.copy()
    for _ in range(ctl.numiter_em):
        x = _em_update(L, w, x)

    converged = False
    for _ in range(ctl.maxiter_sqp):
        x = _em_update(L, w, x)
        x[x <= ctl.zero_threshold_solution] = 0
        j1 = x > ctl.zero_threshold_solution
        f = _objective(L, w, x, z, eps)
        g, H = _grad_hess(L, w, x, eps)
        if 1 + g[j1].min() >= -ctl.convtol_sqp:
            converged = True
            break
        ghat = g - H @ x + 1
        y = x.copy()
        _activesetqp(
            H,
            ghat,
            y,
            maxiter_as,
            ctl.zero_threshold_searchdir,
            ctl.convtol_activeset,
            ctl.identity_contrib_increase,
        )
        x = _line_search(f, L, w, z, g, x, y, eps, ctl.suffdecr_linesearch, ctl.stepsizereduce, ctl.minstepsize)
    if not converged:
        warnings.warn("mixsqp failed to converge within the iteration limit", stacklevel=2)
    x = x / x.sum()
    if m < m0:
        full = np.zeros(m0)
        full[nonzero] = x
        x = full
    return x, converged
