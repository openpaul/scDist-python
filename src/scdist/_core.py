"""scDist main algorithm (port of ``scDist()`` / ``pcDiff()`` from the R package)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, svds

from ._ash import ash
from ._lmm import CoefFit, RandomInterceptLMM, ols

RESULT_COLUMNS = ["dist", "ci_low", "ci_high", "pval"]


# ---------------------------------------------------------------------------
# metadata handling (pandas, polars or a mapping of arrays)
# ---------------------------------------------------------------------------
@dataclass
class _Column:
    values: np.ndarray
    numeric: bool
    levels: list | None  # ordered levels for categorical columns


def _to_column(name: str, obj: Any) -> _Column:
    if isinstance(obj, pd.Series):
        if isinstance(obj.dtype, pd.CategoricalDtype):
            return _Column(obj.to_numpy(dtype=object), False, list(obj.cat.categories))
        if pd.api.types.is_bool_dtype(obj.dtype):
            return _Column(obj.to_numpy(), False, [False, True])
        if pd.api.types.is_numeric_dtype(obj.dtype):
            return _Column(obj.to_numpy(dtype=float), True, None)
        arr = obj.to_numpy(dtype=object)
    else:
        try:  # polars.Series without importing polars
            if type(obj).__module__.startswith("polars"):
                import polars as pl

                dt = obj.dtype
                if dt == pl.Enum or isinstance(dt, pl.Enum):
                    return _Column(np.asarray(obj.to_list(), dtype=object), False, list(dt.categories))
                if dt == pl.Boolean:
                    return _Column(obj.to_numpy(), False, [False, True])
                if dt.is_numeric():
                    return _Column(obj.to_numpy().astype(float), True, None)
                obj = obj.cast(pl.Utf8).to_list()
        except ImportError:  # pragma: no cover
            pass
        arr = np.asarray(obj)
        if arr.dtype.kind == "b":
            return _Column(arr, False, [False, True])
        if arr.dtype.kind in "iuf":
            return _Column(arr.astype(float), True, None)
        arr = arr.astype(object)
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in arr):
        raise ValueError(f"column {name!r} contains missing values")
    return _Column(arr, False, sorted(set(arr.tolist())))


def _get_column(meta: Any, name: str) -> _Column:
    try:
        col = meta[name]
    except (KeyError, TypeError) as err:
        raise KeyError(f"column {name!r} not found in meta data") from err
    c = _to_column(name, col)
    if c.numeric and np.isnan(c.values).any():
        raise ValueError(f"column {name!r} contains missing values")
    return c


def _n_rows(meta: Any) -> int:
    if hasattr(meta, "shape"):
        return int(meta.shape[0])
    return len(next(iter(meta.values())))


def _design_matrix(cols: list[tuple[str, _Column]], idx: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """``model.matrix(~ f1 + f2 + ...)`` with treatment contrasts."""
    n = idx.size
    parts = [np.ones((n, 1))]
    names = ["(Intercept)"]
    for name, c in cols:
        v = c.values[idx]
        if c.numeric:
            parts.append(v[:, None])
            names.append(name)
            continue
        present = set(v.tolist())
        levels = [lv for lv in c.levels if lv in present]
        for lv in levels[1:]:
            parts.append((v == lv).astype(float)[:, None])
            names.append(f"{name}{lv}")
    return np.hstack(parts), names


def _contrast(name: str, col: _Column, idx: np.ndarray | None = None) -> tuple[str, list]:
    """Label of the reported effect (design column 2) and the levels present."""
    if col.numeric:
        return f"{name} (per unit)", []
    v = col.values if idx is None else col.values[idx]
    present = set(v.tolist())
    levels = [lv for lv in col.levels if lv in present]
    if len(levels) < 2:
        return "", levels
    return f"{levels[1]} vs {levels[0]}", levels


def _set_reference(name: str, col: _Column, reference: Any) -> _Column:
    """Make ``reference`` the first level (treating a numeric condition as two groups)."""
    if col.numeric:
        vals = np.array([int(v) if float(v).is_integer() else v for v in col.values], dtype=object)
        col = _Column(vals, False, sorted(set(vals.tolist())))
    present = [lv for lv in col.levels if lv in set(col.values.tolist())]
    match = [lv for lv in present if lv == reference or str(lv) == str(reference)]
    if not match:
        raise ValueError(f"reference {reference!r} is not a level of {name!r}; levels are {present}")
    ref = match[0]
    return _Column(col.values, False, [ref] + [lv for lv in col.levels if lv != ref])


def _make_formula(fixed: Sequence[str], random: Sequence[str]) -> str:
    rhs = list(fixed) + [f"(1|{r})" for r in random]
    return "y~" + ("+".join(rhs) if rhs else "1")


# ---------------------------------------------------------------------------
# PCA (prcomp_irlba(x, n = d): centred, unscaled)
# ---------------------------------------------------------------------------
SVD_MAX_ELEMENTS = 250_000  # full SVD below this size (n x G); exact and cheap
GRAM_MAX_DIM = 8_000  # eigendecomposition of the smaller Gram matrix up to this size


def _pca(X, d: int, method: str = "auto"):
    """Top-``d`` PCA of the column-centred matrix.

    ``method``: ``"svd"`` (full SVD), ``"gram"`` (eigh of the smaller Gram
    matrix, top ``d`` eigenpairs only), ``"arpack"`` (implicitly centred
    Lanczos), or ``"auto"`` which picks by size.
    """
    n, G = X.shape
    if d >= min(n, G):
        raise ValueError(f"d = {d} must be smaller than min(n_cells, n_genes) = {min(n, G)} in every cluster")
    if sparse.issparse(X):
        X = sparse.csr_matrix(X, dtype=float)
        mu = np.asarray(X.mean(axis=0)).ravel()
    else:
        X = np.asarray(X, dtype=float)
        mu = X.mean(axis=0)
    if method == "auto":
        if n * G <= SVD_MAX_ELEMENTS:
            method = "svd"
        elif min(n, G) <= GRAM_MAX_DIM:
            method = "gram"
        else:
            method = "arpack"

    if method == "svd":
        C = (X.toarray() if sparse.issparse(X) else X) - mu
        _, s, Vt = np.linalg.svd(C, full_matrices=False)
        s, V = s[:d], Vt[:d].T
    elif method == "gram":
        m = min(n, G)
        if G <= n:  # C'C = X'X - n mu mu'
            K = X.T @ X
            K = (K.toarray() if sparse.issparse(K) else K) - n * np.outer(mu, mu)
        else:  # CC' = XX' - a 1' - 1 a' + (mu.mu) 11',  a = X mu
            K = X @ X.T
            K = K.toarray() if sparse.issparse(K) else np.asarray(K)
            a = np.asarray(X @ mu).ravel()
            K = K - a[:, None] - a[None, :] + mu @ mu
        evals, evecs = linalg.eigh(K, subset_by_index=[m - d, m - 1], overwrite_a=True)
        evals, evecs = evals[::-1], evecs[:, ::-1]
        s = np.sqrt(np.clip(evals, 0, None))
        if G <= n:
            V = evecs
        else:
            V = (np.asarray(X.T @ evecs) - np.outer(mu, evecs.sum(axis=0))) / np.where(s > 0, s, 1)
            V /= np.linalg.norm(V, axis=0)
    elif method == "arpack":
        ones = np.ones(n)

        def mv(v):
            return X @ v - ones * (mu @ v)

        def rmv(u):
            return X.T @ u - mu * u.sum()

        def mm(M):
            return X @ M - np.outer(ones, mu @ M)

        def rmm(M):
            return X.T @ M - np.outer(mu, M.sum(axis=0))

        op = LinearOperator((n, G), matvec=mv, rmatvec=rmv, matmat=mm, rmatmat=rmm, dtype=float)
        _, s, Vt = svds(op, k=d, v0=np.ones(min(n, G)) / np.sqrt(min(n, G)), tol=1e-10)
        order = np.argsort(s)[::-1]
        s, V = s[order], Vt[order].T
    else:
        raise ValueError(f"unknown PCA method {method!r}")
    # deterministic signs: largest absolute loading positive
    sign = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    sign[sign == 0] = 1
    V = V * sign
    scores = np.asarray(X @ V) - mu @ V
    sdev = s / np.sqrt(max(n - 1, 1))
    return V, scores, sdev


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
@dataclass
class ClusterFit:
    """Per-cluster details (``out$vals[[cluster]]`` in R)."""

    beta: np.ndarray
    beta_sd: np.ndarray
    dfs: np.ndarray
    dist_sq_hat: float
    dist_sq_se: float
    dist_sq_se_r: float
    W: float
    W_max: float
    p_sum: float
    p_max: float
    dist_post_med: float
    dist_post_lb: float
    dist_post_ub: float
    lam: np.ndarray
    loadings: np.ndarray
    beta_hat: np.ndarray
    n_cells: int
    theta: np.ndarray | None = None
    sigma: np.ndarray | None = None
    scores: np.ndarray | None = None
    obs_idx: np.ndarray | None = None
    ash_pi: np.ndarray | None = None
    ash_a: np.ndarray | None = None
    ash_b: np.ndarray | None = None


@dataclass
class ScDistResult:
    """Output of :func:`scdist`.

    ``results`` has one row per analysed cluster with columns

    * ``dist`` – posterior median of the distance (R: ``Dist.``),
    * ``ci_low`` / ``ci_high`` – 95% posterior interval (R: ``95% CI (low/upper)``),
    * ``pval`` – Monte Carlo p-value of the sum test (R: ``p.val``),
    * ``fdr`` – Benjamini–Hochberg adjusted ``pval``,
    * ``dist_sq_hat`` / ``dist_sq_se`` – moment estimate of the *squared*
      distance and its standard error (corrected formula, see README),
    * ``p_max`` – Monte Carlo p-value of the max test,
    * ``n_cells``.
    """

    results: pd.DataFrame
    vals: dict[Any, ClusterFit]
    design: str
    gene_names: np.ndarray
    skipped: dict[Any, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def to_polars(self):
        import polars as pl

        cols = {"cluster": [str(c) for c in self.results.index]}
        cols.update({c: self.results[c].to_numpy() for c in self.results.columns})
        return pl.DataFrame(cols)

    def __repr__(self) -> str:  # pragma: no cover
        return f"ScDistResult(design={self.design!r}, n_clusters={len(self.vals)})\n{self.results}"


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)[::-1]
    ranked = p[order] * n / np.arange(n, 0, -1)
    q = np.minimum(1, np.minimum.accumulate(ranked))
    out = np.empty(n)
    out[order] = q
    return out


# ---------------------------------------------------------------------------
# main entry point (matrix level)
# ---------------------------------------------------------------------------
def scdist_matrix(
    X,
    meta: Any,
    fixed_effects: str | Sequence[str],
    clusters: str,
    random_effects: str | Sequence[str] | None = None,
    *,
    reference: Any = None,
    d: int = 20,
    truncate: bool = False,
    min_cells: int = 20,
    weights: np.ndarray | None = None,
    gene_names: Sequence[str] | None = None,
    n_post: int = 10_000,
    n_mc: int = 100_000,
    random_state: int | np.random.Generator | None = 0,
    keep_scores: bool = False,
    verbose: bool = False,
) -> ScDistResult:
    """Run scDist on a cells x genes matrix.

    Parameters
    ----------
    X
        Normalised expression, **cells x genes** (dense or scipy sparse).  Note
        that the R function takes genes x cells.
    meta
        Per-cell metadata: pandas or polars DataFrame, or a mapping of arrays.
    fixed_effects
        Fixed-effect columns; the first is the condition of interest and must
        be numeric or have exactly two levels.  Further columns are covariates.
    clusters
        Column with the cell-type annotation.
    random_effects
        Columns used as random intercepts, typically the sample/patient id.
    reference
        Level of the condition used as the baseline (e.g. ``"healthy"``); the
        other level is compared against it. Without it the first level
        (sorted, or the Categorical order) is the reference.
    d, truncate, min_cells, weights
        As in R (``min.count.per.cell`` is ``min_cells``).
    n_post, n_mc
        Number of posterior draws (R: 1e4) and Monte Carlo draws for the
        p-value (R: 1e5).
    random_state
        Seed or :class:`numpy.random.Generator` for the stochastic steps.
    keep_scores
        Store per-cluster PC scores and cell indices in ``vals``.
    """
    fixed = [fixed_effects] if isinstance(fixed_effects, str) else list(fixed_effects)
    random = (
        []
        if random_effects is None
        else ([random_effects] if isinstance(random_effects, str) else list(random_effects))
    )
    if not fixed:
        raise ValueError("at least one fixed effect (the condition) is required")
    n_cells, G = X.shape
    if _n_rows(meta) != n_cells:
        raise ValueError(f"meta data has {_n_rows(meta)} rows but X has {n_cells} cells")
    if gene_names is None:
        gene_names = np.arange(G).astype(str)
    gene_names = np.asarray(gene_names).astype(str)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (G,):
            raise ValueError("weights must have one entry per gene")
        if np.any(weights < 0):
            raise ValueError("weights must be non-negative")
    if min_cells < d:
        warnings.warn("min_cells must be at least d, setting min_cells to d.", stacklevel=2)
        min_cells = d
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)

    fixed_cols = [(f, _get_column(meta, f)) for f in fixed]
    if reference is not None:
        fixed_cols[0] = (fixed[0], _set_reference(fixed[0], fixed_cols[0][1], reference))
    contrast, cond_levels = _contrast(*fixed_cols[0])
    if len(cond_levels) > 2:
        raise ValueError(
            f"condition {fixed[0]!r} has {len(cond_levels)} levels {cond_levels}; scDist compares two groups. "
            f"Subset to the two levels you want to compare, e.g. "
            f"adata[adata.obs[{fixed[0]!r}].isin([{cond_levels[0]!r}, {cond_levels[1]!r}])]."
        )
    random_cols = [(r, _get_column(meta, r)) for r in random]
    cl = _get_column(meta, clusters)
    cl_values = cl.values
    if cl.numeric:
        labels = np.unique(cl_values)
        labels = [int(v) if float(v).is_integer() else v for v in labels]
        cl_values = np.array([int(v) if float(v).is_integer() else v for v in cl_values], dtype=object)
    else:
        present = set(cl_values.tolist())
        labels = [lv for lv in cl.levels if lv in present]

    if sparse.issparse(X):
        X = sparse.csr_matrix(X)
    _check_finite(X, gene_names)

    vals: dict[Any, ClusterFit] = {}
    skipped: dict[Any, str] = {}
    rows = []
    for lab in labels:
        idx = np.flatnonzero(cl_values == lab)
        if verbose:
            print(f"scdist: cluster {lab} ({idx.size} cells)")
        if idx.size < min_cells:
            skipped[lab] = f"fewer than min_cells={min_cells} cells ({idx.size})"
            continue
        Xs = X[idx]
        if any(np.unique(c.values[idx]).size < 2 for _, c in fixed_cols + random_cols):
            warnings.warn(
                f"Skipping cluster {lab} that has only one sampled level for a fixed or random effect.",
                stacklevel=2,
            )
            skipped[lab] = "only one sampled level for a fixed or random effect"
            continue
        ct_contrast, _ = _contrast(fixed[0], fixed_cols[0][1], idx)
        V, scores, sdev = _pca(Xs, d)
        if weights is not None:
            # R: pca$x <- normalized_counts.sub %*% (rotation * sqrt(weights)); uncentred
            scores = np.asarray(Xs @ (V * np.sqrt(weights)[:, None]))
        fit = _pc_diff(scores, fixed_cols, random_cols, idx, d, truncate, n_post, n_mc, rng)
        cf = ClusterFit(
            **fit,
            lam=sdev[:d],
            loadings=V,
            beta_hat=V @ fit["beta"],
            n_cells=int(idx.size),
            scores=scores if keep_scores else None,
            obs_idx=idx if keep_scores else None,
        )
        vals[lab] = cf
        rows.append(
            (
                lab,
                cf.dist_post_med,
                cf.dist_post_lb,
                cf.dist_post_ub,
                cf.p_sum,
                cf.dist_sq_hat,
                cf.dist_sq_se,
                cf.p_max,
                cf.n_cells,
                ct_contrast,
            )
        )

    res = pd.DataFrame(
        rows, columns=["cluster", *RESULT_COLUMNS, "dist_sq_hat", "dist_sq_se", "p_max", "n_cells", "contrast"]
    ).set_index("cluster")
    res.index = res.index.astype(str)
    res.index.name = None
    res.insert(4, "fdr", _bh(res["pval"].to_numpy()))
    params = dict(
        contrast=contrast,
        reference=str(cond_levels[0]) if cond_levels else "",
        fixed_effects=fixed,
        random_effects=random,
        clusters=clusters,
        d=d,
        truncate=truncate,
        min_cells=min_cells,
        n_post=n_post,
        n_mc=n_mc,
        weighted=weights is not None,
    )
    return ScDistResult(
        results=res,
        vals=vals,
        design=_make_formula(fixed, random),
        gene_names=gene_names,
        skipped=skipped,
        params=params,
    )


def _check_finite(X, gene_names: np.ndarray) -> None:
    """Raise a helpful error if the expression matrix contains NaN/inf."""
    if sparse.issparse(X):
        if np.isfinite(X.data).all():
            return
        bad = np.unique(X.indices[~np.isfinite(X.data)])
    else:
        # a column sum is non-finite iff the column has a NaN/inf (no n x G temporary)
        colsum = np.asarray(X.sum(axis=0, dtype=np.float64)).ravel()
        if np.isfinite(colsum).all():
            return
        bad = np.flatnonzero(~np.isfinite(colsum))
    shown = ", ".join(map(str, gene_names[bad[:5]])) + (", ..." if bad.size > 5 else "")
    raise ValueError(
        f"expression matrix contains NaN or infinite values in {bad.size} gene(s): {shown}. "
        "Pearson residuals are NaN for genes with zero counts in all cells; remove them before "
        "normalising, e.g. sc.pp.filter_genes(adata, min_counts=1), or subset to highly variable genes."
    )


def _pc_diff(scores, fixed_cols, random_cols, idx, d, truncate, n_post, n_mc, rng) -> dict:
    X, _ = _design_matrix(fixed_cols, idx)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("fixed-effects design matrix is rank deficient within a cluster")
    fits: list[CoefFit]
    if random_cols:
        groups = [c.values[idx] for _, c in random_cols]
        model = RandomInterceptLMM(X, groups)
        fits = [model.fit(scores[:, k]) for k in range(d)]
    else:
        fits = ols(X, scores[:, :d])
    beta = np.array([f.estimate for f in fits])
    beta_sd = np.array([f.std_error for f in fits])
    dfs = np.array([f.df for f in fits])

    fit = ash(beta, beta_sd)
    post = fit.post_sample(n_post, rng)
    D_post = np.sqrt(np.sum(post**2, axis=1))
    med = float(np.median(D_post))
    lb, ub = (float(v) for v in np.quantile(D_post, [0.025, 0.975]))

    D_hat = float(np.sum(beta**2 - beta_sd**2))
    if truncate:
        D_hat = max(D_hat, 0.0)
    # Var(bhat^2) = 4 b^2 s^2 + 2 s^4, with b^2 estimated by bhat^2 - s^2
    var_corr = np.sum(4 * (beta**2 - beta_sd**2) * beta_sd**2 + 2 * beta_sd**4)
    var_r = np.sum(4 * (beta**2 - beta_sd**2) * beta_sd**2 + 2 * beta_sd**2)  # R's formula
    # the plug-in variance can be negative (b^2 - s^2 < 0 on noisy PCs); report NaN, not 0
    D_se = float(np.sqrt(var_corr)) if var_corr >= 0 else float("nan")
    D_se_r = float(np.sqrt(var_r)) if var_r >= 0 else 0.0

    z2 = (beta / beta_sd) ** 2
    W, W_max = float(z2.sum()), float(z2.max())
    mysum = np.zeros(n_mc)
    mymax = np.zeros(n_mc)
    for k in range(d):
        f = rng.f(1.0, dfs[k], size=n_mc)
        mysum += f
        mymax = np.maximum(mymax, f)
    p_sum = (np.sum(mysum > W) + 1) / (n_mc + 1)
    p_max = (np.sum(mymax > W_max) + 1) / (n_mc + 1)

    theta = np.array([f.theta for f in fits]) if random_cols else None
    sigma = np.array([f.sigma for f in fits])
    return dict(
        beta=beta,
        beta_sd=beta_sd,
        dfs=dfs,
        dist_sq_hat=D_hat,
        dist_sq_se=D_se,
        dist_sq_se_r=D_se_r,
        W=W,
        W_max=W_max,
        p_sum=float(p_sum),
        p_max=float(p_max),
        dist_post_med=med,
        dist_post_lb=lb,
        dist_post_ub=ub,
        theta=theta,
        sigma=sigma,
        ash_pi=fit.fitted_g.pi,
        ash_a=fit.fitted_g.a,
        ash_b=fit.fitted_g.b,
    )
