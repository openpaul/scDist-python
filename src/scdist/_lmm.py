"""Linear models and random-intercept linear mixed models.

Replicates what scDist obtains from ``lm`` and ``lmerTest::lmer(REML = TRUE)``
for formulas of the form ``y ~ f1 + f2 + ... + (1|r1) + (1|r2) ...``:
the coefficient, its standard error and its degrees of freedom (``n - p`` for
``lm``; Satterthwaite for ``lmer``).

The mixed model follows the lme4 formulation: relative covariance factor
``Lambda = diag(theta_r)`` per grouping factor, the profiled REML criterion is
minimised over ``theta >= 0``, and Satterthwaite's df use lmerTest's recipe:
numerical Hessian of the *non-profiled* REML deviance in ``(theta, sigma)`` and
the numerical Jacobian of ``Var(beta)`` w.r.t. the same parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize

from . import _numderiv

BOUNDARY_TOL = 1e-5  # lme4::lmerControl(boundary.tol)
THETA_MAX = 1e4  # sd(random effect) / sd(residual); far beyond realistic values
THETA_GRID = np.concatenate([[0.0], np.logspace(-4, 4, 41)])  # initial grid for 1-d fits


@dataclass
class CoefFit:
    """Statistics for one coefficient (the second column of the design)."""

    estimate: float
    std_error: float
    df: float
    theta: np.ndarray | None = None
    sigma: float | None = None


def ols(X: np.ndarray, Y: np.ndarray, coef: int = 1) -> list[CoefFit]:
    """OLS for every column of ``Y``; mirrors ``summary(lm(...))$coefficients``."""
    n, p = X.shape
    Q, R = np.linalg.qr(X)
    B = linalg.solve_triangular(R, Q.T @ Y)
    resid = Y - X @ B
    sigma2 = np.sum(resid**2, axis=0) / (n - p)
    Rinv = linalg.solve_triangular(R, np.eye(p))
    xtx_inv_cc = np.sum(Rinv[coef] ** 2)
    se = np.sqrt(sigma2 * xtx_inv_cc)
    return [
        CoefFit(estimate=float(B[coef, j]), std_error=float(se[j]), df=float(n - p), sigma=float(np.sqrt(sigma2[j])))
        for j in range(Y.shape[1])
    ]


@dataclass
class _YStats:
    Zty: np.ndarray
    Xty: np.ndarray
    yty: float


class RandomInterceptLMM:
    """REML fit of ``y = X beta + Z b + e`` with independent random intercepts.

    Parameters
    ----------
    X
        ``n x p`` fixed-effects design.
    groups
        list of integer-coded grouping factors (each length ``n``).
    """

    def __init__(self, X: np.ndarray, groups: list[np.ndarray]):
        self.X = np.asarray(X, dtype=float)
        n, p = self.X.shape
        self.n, self.p = n, p
        offsets, codes_all, fac = [], [], []
        off = 0
        for r, codes in enumerate(groups):
            _, inv = np.unique(np.asarray(codes), return_inverse=True)
            q = int(inv.max()) + 1
            codes_all.append(inv)
            offsets.append(off)
            fac.extend([r] * q)
            off += q
        self.q = off
        self.codes = [c + o for c, o in zip(codes_all, offsets)]
        self.fac = np.asarray(fac)
        self.nf = len(groups)
        q = self.q
        self.ZtZ = np.zeros((q, q))
        for ci in self.codes:
            for cj in self.codes:
                self.ZtZ += np.bincount(ci * q + cj, minlength=q * q).reshape(q, q)
        self.ZtX = self._Zt(self.X)
        self.XtX = self.X.T @ self.X
        self._eye_q = np.eye(q)

    def _Zt(self, M: np.ndarray) -> np.ndarray:
        """Z' M for M of shape (n,) or (n, k), using the integer codes."""
        M2 = M.reshape(self.n, -1)
        out = np.zeros((self.q, M2.shape[1]))
        for c in self.codes:
            for j in range(M2.shape[1]):
                out[:, j] += np.bincount(c, weights=M2[:, j], minlength=self.q)
        return out.reshape((self.q, *M.shape[1:]))

    def stats(self, y: np.ndarray) -> _YStats:
        """Sufficient statistics of a response; all REML quantities depend on y only through these."""
        y = np.asarray(y, dtype=float)
        return _YStats(Zty=self._Zt(y), Xty=self.X.T @ y, yty=float(y @ y))

    def _as_stats(self, y) -> _YStats:
        return y if isinstance(y, _YStats) else self.stats(y)

    # -- core linear algebra, lme4's PLS ------------------------------------
    def _solve(self, theta: np.ndarray, y):
        """Penalised least squares at ``theta``; cost independent of n."""
        st = self._as_stats(y)
        lam = theta[self.fac]
        A = (lam[:, None] * self.ZtZ * lam[None, :]) + self._eye_q
        Lc = np.linalg.cholesky(A)
        RZX = linalg.solve_triangular(Lc, lam[:, None] * self.ZtX, lower=True, check_finite=False)
        M = self.XtX - RZX.T @ RZX
        RXt = np.linalg.cholesky(M)  # lower; RX = RXt.T
        cu = linalg.solve_triangular(Lc, lam * st.Zty, lower=True, check_finite=False)
        cb = linalg.solve_triangular(RXt, st.Xty - RZX.T @ cu, lower=True, check_finite=False)
        beta = linalg.solve_triangular(RXt.T, cb, lower=False, check_finite=False)
        # penalised weighted RSS: ||y - X beta - Z Lambda u||^2 + ||u||^2
        pwrss = st.yty - cu @ cu - cb @ cb
        ldL2 = 2 * np.sum(np.log(np.abs(np.diag(Lc))))
        ldRX2 = 2 * np.sum(np.log(np.abs(np.diag(RXt))))
        return beta, pwrss, ldL2, ldRX2, RXt

    def reml_profiled(self, theta: np.ndarray, y: np.ndarray) -> float:
        _, pwrss, ldL2, ldRX2, _ = self._solve(theta, y)
        nmp = self.n - self.p
        if pwrss <= 0:
            return np.inf
        return ldL2 + ldRX2 + nmp * (1 + np.log(2 * np.pi * pwrss / nmp))

    def deviance_vp(self, varpar: np.ndarray, y: np.ndarray) -> float:
        """lmerTest:::devfun_vp (REML)."""
        theta, sigma2 = varpar[:-1], varpar[-1] ** 2
        _, pwrss, ldL2, ldRX2, _ = self._solve(theta, y)
        dev = ldL2 + pwrss / sigma2 + self.n * np.log(2 * np.pi * sigma2)
        return dev + ldRX2 - self.p * np.log(2 * np.pi * sigma2)

    def covbeta(self, varpar: np.ndarray, y: np.ndarray) -> np.ndarray:
        """lmerTest:::get_covbeta."""
        theta, sigma = varpar[:-1], varpar[-1]
        *_, RXt = self._solve(theta, y)
        RXi = linalg.solve_triangular(RXt.T, np.eye(self.p), lower=False)
        return sigma**2 * (RXi @ RXi.T)

    # -- fitting ------------------------------------------------------------
    def fit_theta(self, y: np.ndarray) -> np.ndarray:
        y = self._as_stats(y)

        def f(t):
            try:
                val = self.reml_profiled(np.asarray(t, dtype=float), y)
            except np.linalg.LinAlgError:
                return np.inf
            return val if np.isfinite(val) else np.inf

        if self.nf == 1:
            return self._fit_theta_1d(f)

        bounds = [(0.0, THETA_MAX)] * self.nf
        candidates = []
        for start in (np.ones(self.nf), np.full(self.nf, 0.1)):
            candidates.append(
                optimize.minimize(
                    f,
                    start,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000},
                )
            )
        candidates.append(
            optimize.minimize(
                f,
                np.ones(self.nf),
                method="Powell",
                bounds=bounds,
                options={"xtol": 1e-10, "ftol": 1e-14, "maxiter": 20000},
            )
        )
        best = min(candidates, key=lambda r: r.fun)
        theta = np.clip(np.asarray(best.x, dtype=float), 0.0, THETA_MAX)
        fbest = f(theta)
        # refine the best candidate with a final gradient-based pass
        res = optimize.minimize(
            f,
            theta,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2000},
        )
        if res.fun <= fbest:
            theta, fbest = np.asarray(res.x, dtype=float), res.fun
        return self._snap_boundary(f, theta, fbest)

    @staticmethod
    def _snap_boundary(f, theta, fbest):
        """lme4 boundary check: snap parameters close to 0 onto the boundary."""
        for k in range(theta.size):
            if theta[k] < BOUNDARY_TOL:
                t0 = theta.copy()
                t0[k] = 0.0
                f0 = f(t0)
                if f0 <= fbest:
                    theta, fbest = t0, f0
        return theta

    def _fit_theta_1d(self, f):
        """Global 1-d search: log-spaced grid over [0, THETA_MAX], then Brent in the best bracket."""
        grid = THETA_GRID
        vals = np.array([f(np.array([t])) for t in grid])
        i = int(np.argmin(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        r = optimize.minimize_scalar(
            lambda t: f(np.array([t])), bounds=(lo, hi), method="bounded", options={"xatol": 1e-12, "maxiter": 500}
        )
        theta, fbest = (np.array([r.x]), r.fun) if r.fun <= vals[i] else (np.array([grid[i]]), vals[i])
        return self._snap_boundary(f, theta, fbest)

    def fit(self, y: np.ndarray, coef: int = 1) -> CoefFit:
        y = self.stats(y)
        theta = self.fit_theta(y)
        beta, pwrss, *_ = self._solve(theta, y)
        sigma = np.sqrt(pwrss / (self.n - self.p))
        varpar = np.concatenate([theta, [sigma]])
        vcov = self.covbeta(varpar, y)
        var_con = vcov[coef, coef]

        h = _numderiv.hessian(lambda vp: self.deviance_vp(vp, y), varpar)
        evals, evecs = np.linalg.eigh(h)
        pos = evals > 1e-8
        h_inv = (evecs[:, pos] / evals[pos]) @ evecs[:, pos].T
        vcov_varpar = 2 * h_inv
        jac = _numderiv.jacobian(lambda vp: self.covbeta(vp, y).ravel(), varpar)
        grad = jac[coef * self.p + coef]
        satt_denom = grad @ vcov_varpar @ grad
        ddf = 2 * var_con**2 / satt_denom
        return CoefFit(
            estimate=float(beta[coef]),
            std_error=float(np.sqrt(var_con)),
            df=float(ddf),
            theta=theta,
            sigma=float(sigma),
        )
