"""Port of the Richardson-extrapolation derivatives from the R package numDeriv.

lmerTest computes Satterthwaite degrees of freedom from a numerical Hessian
(``numDeriv::hessian``) and Jacobian (``numDeriv::jacobian``).  Using the same
step sizes and extrapolation scheme keeps our degrees of freedom identical to
lmerTest up to floating point noise, including on boundary (singular) fits
where the derivatives are evaluated at negative variance parameters.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_ZERO_TOL = np.sqrt(np.finfo(float).eps / 7e-7)


def _step(x: np.ndarray, d: float, eps: float) -> np.ndarray:
    return np.abs(d * x) + eps * (np.abs(x) < _ZERO_TOL)


def _richardson(a: np.ndarray, r: int) -> np.ndarray:
    """Richardson extrapolation along axis 0 (numDeriv, v = 2)."""
    a = a.copy()
    for m in range(1, r):
        f = 4.0**m
        a = (a[1 : r + 1 - m] * f - a[: r - m]) / (f - 1)
    return a[0]


def hessian(
    func: Callable[[np.ndarray], float],
    x: np.ndarray,
    *,
    eps: float = 1e-4,
    d: float = 0.1,
    r: int = 4,
    v: float = 2.0,
) -> np.ndarray:
    """``numDeriv::hessian(func, x)`` with method ``"Richardson"`` (via genD)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    f0 = float(func(x))
    h0 = _step(x, d, eps)
    hdiag = np.zeros(n)
    H = np.zeros((n, n))
    for i in range(n):
        h = h0.copy()
        ha = np.zeros(r)
        for k in range(r):
            e = np.zeros(n)
            e[i] = h[i]
            f1 = func(x + e)
            f2 = func(x - e)
            ha[k] = (f1 - 2 * f0 + f2) / h[i] ** 2
            h = h / v
        hdiag[i] = _richardson(ha, r)
        H[i, i] = hdiag[i]
    for i in range(n):
        for j in range(i):
            h = h0.copy()
            da = np.zeros(r)
            for k in range(r):
                e = np.zeros(n)
                e[i] += h[i]
                e[j] += h[j]
                f1 = func(x + e)
                f2 = func(x - e)
                da[k] = (
                    f1 - 2 * f0 + f2 - hdiag[i] * h[i] ** 2 - hdiag[j] * h[j] ** 2
                ) / (2 * h[i] * h[j])
                h = h / v
            H[i, j] = H[j, i] = _richardson(da, r)
    return H


def jacobian(
    func: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    *,
    eps: float = 1e-4,
    d: float = 1e-4,
    r: int = 4,
    v: float = 2.0,
) -> np.ndarray:
    """``numDeriv::jacobian(func, x)`` with method ``"Richardson"``.

    Returns an array of shape ``(len(func(x)), len(x))``.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    f0 = np.atleast_1d(np.asarray(func(x), dtype=float)).ravel()
    h = _step(x, d, eps)
    a = np.zeros((r, f0.size, n))
    for k in range(r):
        for i in range(n):
            e = np.zeros(n)
            e[i] = h[i]
            fp = np.ravel(func(x + e))
            fm = np.ravel(func(x - e))
            a[k, :, i] = (fp - fm) / (2 * h[i])
        h = h / v
    return _richardson(a, r)
