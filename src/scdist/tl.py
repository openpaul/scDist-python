"""Scanpy-style interface: ``scdist.tl.scdist(adata, ...)`` (also ``scdist.scdist``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._core import ClusterFit, ScDistResult, scdist_matrix

_ARRAY_FIELDS = ("beta", "beta_sd", "dfs", "lam", "sigma", "theta", "ash_pi", "ash_a", "ash_b")
_SCALAR_FIELDS = (
    "dist_sq_hat",
    "dist_sq_se",
    "dist_sq_se_r",
    "W",
    "W_max",
    "p_sum",
    "p_max",
    "dist_post_med",
    "dist_post_lb",
    "dist_post_ub",
    "n_cells",
)


def _get_matrix(adata, layer: str | None, use_raw: bool):
    if use_raw and layer is not None:
        raise ValueError("use either `layer` or `use_raw`, not both")
    if use_raw:
        if adata.raw is None:
            raise ValueError("adata.raw is None")
        return adata.raw.X, np.asarray(adata.raw.var_names)
    X = adata.layers[layer] if layer is not None else adata.X
    return X, np.asarray(adata.var_names)


def scdist(
    adata,
    fixed_effects: str | Sequence[str],
    clusters: str,
    random_effects: str | Sequence[str] | None = None,
    *,
    reference=None,
    layer: str | None = None,
    use_raw: bool = False,
    d: int = 20,
    truncate: bool = False,
    min_cells: int = 20,
    weights: str | np.ndarray | None = None,
    n_post: int = 10_000,
    n_mc: int = 100_000,
    random_state: int | np.random.Generator | None = 0,
    key_added: str = "scdist",
    store_loadings: bool = False,
    copy: bool = False,
    verbose: bool = False,
):
    """Estimate condition-induced distances per cell type (scDist).

    Expects **normalised** expression (e.g. log-normalised or scaled/Pearson
    residuals, as in the paper) in ``adata.X``, ``adata.layers[layer]`` or
    ``adata.raw``.  The first entry of ``fixed_effects`` is the condition of
    interest; ``random_effects`` (typically the sample/patient id) are fit as
    random intercepts.

    Results are written to

    * ``adata.uns[key_added]`` – ``results`` (DataFrame; one row per cell type
      with ``dist``, ``ci_low``, ``ci_high``, ``pval``, ``fdr``, ...),
      ``params``, ``design``, ``skipped`` and per-cluster details in
      ``clusters``,
    * ``adata.varm[f"{key_added}_beta_hat"]`` – genes x cell types estimated
      condition differences projected back to gene space (R ``beta.hat``).

    Use :func:`get_result` to obtain a :class:`~scdist.ScDistResult`.

    Parameters
    ----------
    reference
        Level of the condition used as the baseline, e.g. ``"healthy"``.
    weights
        Optional non-negative gene weights, an array or the name of a
        column in ``adata.var``.
    store_loadings
        Also store per-cluster PC loadings (genes x d) in ``uns``.
    copy
        Return a modified copy instead of writing to ``adata``.

    Returns
    -------
    ``None``, or the modified copy of ``adata`` if ``copy=True``.
    """
    adata = adata.copy() if copy else adata
    X, genes = _get_matrix(adata, layer, use_raw)
    if isinstance(weights, str):
        var = adata.raw.var if use_raw else adata.var
        weights = var[weights].to_numpy(dtype=float)
    res = scdist_matrix(
        X,
        adata.obs,
        fixed_effects,
        clusters,
        random_effects,
        reference=reference,
        d=d,
        truncate=truncate,
        min_cells=min_cells,
        weights=weights,
        gene_names=genes,
        n_post=n_post,
        n_mc=n_mc,
        random_state=random_state,
        verbose=verbose,
    )
    adata.uns[key_added] = result_to_uns(res, store_loadings=store_loadings)
    beta_hat = pd.DataFrame({str(ct): v.beta_hat for ct, v in res.vals.items()}, index=pd.Index(genes, dtype=str))
    if not use_raw:
        adata.varm[f"{key_added}_beta_hat"] = beta_hat.to_numpy() if beta_hat.shape[1] else np.zeros((len(genes), 0))
        adata.uns[key_added]["beta_hat_columns"] = np.asarray(list(beta_hat.columns), dtype=str)
    else:
        adata.uns[key_added]["beta_hat"] = beta_hat
    return adata if copy else None


def result_to_uns(res: ScDistResult, store_loadings: bool = False) -> dict[str, Any]:
    """Convert a result into an h5ad-serialisable ``dict``."""
    params = {}
    for k, v in res.params.items():
        params[k] = np.asarray(v, dtype=str) if isinstance(v, list) else v
    clusters = {}
    for ct, v in res.vals.items():
        entry = {f: np.asarray(getattr(v, f)) for f in _ARRAY_FIELDS if getattr(v, f) is not None}
        entry.update({f: getattr(v, f) for f in _SCALAR_FIELDS})
        if store_loadings:
            entry["loadings"] = np.asarray(v.loadings)
        clusters[str(ct)] = entry
    return {
        "results": res.results.copy(),
        "params": params,
        "design": res.design,
        "skipped": {str(k): str(v) for k, v in res.skipped.items()},
        "clusters": clusters,
        "gene_names": np.asarray(res.gene_names, dtype=str),
    }


def get_result(adata, key: str = "scdist") -> ScDistResult:
    """Rebuild a :class:`~scdist.ScDistResult` from ``adata.uns[key]``."""
    u = adata.uns[key]
    if "beta_hat" in u:
        bh = u["beta_hat"]
    else:
        cols = [str(c) for c in u.get("beta_hat_columns", [])]
        bh = pd.DataFrame(np.asarray(adata.varm[f"{key}_beta_hat"]), columns=cols)
    vals = {}
    for ct, e in u["clusters"].items():
        kw = {f: (np.asarray(e[f]) if f in e else None) for f in _ARRAY_FIELDS}
        kw.update({f: (int(e[f]) if f == "n_cells" else float(e[f])) for f in _SCALAR_FIELDS})
        vals[ct] = ClusterFit(
            **kw,
            loadings=np.asarray(e["loadings"]) if "loadings" in e else None,
            beta_hat=np.asarray(bh[ct]),
        )
    params = {}
    for k, v in dict(u["params"]).items():
        params[k] = list(np.asarray(v).astype(str)) if isinstance(v, np.ndarray) else v
    return ScDistResult(
        results=u["results"],
        vals=vals,
        design=str(u["design"]),
        gene_names=np.asarray(u["gene_names"]).astype(str),
        skipped=dict(u.get("skipped", {})),
        params=params,
    )


def to_obs(
    adata,
    key: str = "scdist",
    columns: str | Sequence[str] = "dist",
    prefix: str | None = None,
) -> list[str]:
    """Copy per-cell-type results into ``adata.obs`` (e.g. to colour a UMAP).

    Every cell gets the value of its cell type; cells of cell types that were
    not analysed (too few cells, single level) get NaN.

    Example
    -------
    >>> scdist.tl.to_obs(adata)  # adds obs["scdist_dist"]
    >>> sc.pl.umap(adata, color="scdist_dist")

    Parameters
    ----------
    columns
        Column(s) of the results table, e.g. ``"dist"``, ``["dist", "fdr"]``.
    prefix
        Prefix of the new obs columns; defaults to ``key``.

    Returns
    -------
    Names of the added obs columns.
    """
    u = adata.uns[key]
    res = u["results"]
    labels = adata.obs[str(u["params"]["clusters"])].astype(str).to_numpy()
    cols = [columns] if isinstance(columns, str) else list(columns)
    names = []
    for c in cols:
        if c not in res.columns:
            raise KeyError(f"{c!r} is not a column of adata.uns[{key!r}]['results']: {list(res.columns)}")
        name = f"{prefix or key}_{c}"
        mapped = pd.Series(labels, index=adata.obs_names).map(res[c].to_dict())
        adata.obs[name] = mapped.astype(float) if pd.api.types.is_numeric_dtype(res[c]) else mapped
        names.append(name)
    return names
