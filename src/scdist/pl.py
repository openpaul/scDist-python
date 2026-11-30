"""Plots (ports of ``DistPlot``, ``FDRDistPlot``, ``plotBetas``, ``distGenes``).

Every function takes either a :class:`~scdist.ScDistResult` or an AnnData
object on which :func:`scdist.tl.scdist` was run (``key`` selects the entry),
and returns the matplotlib ``Axes``.  Requires ``matplotlib``
(``pip install scdist[plot]``).
"""

from __future__ import annotations

import numpy as np

from ._core import ScDistResult


def _result(obj, key: str) -> ScDistResult:
    if isinstance(obj, ScDistResult):
        return obj
    from .tl import get_result

    return get_result(obj, key)


def _ax(ax, figsize=(5, 4)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _cluster_fit(res: ScDistResult, cluster):
    for k, v in res.vals.items():
        if str(k) == str(cluster):
            return v
    raise KeyError(f"cluster {cluster!r} not in result")


def dist_plot(obj, key: str = "scdist", ax=None):
    """Estimated distance with 95% interval per cell type (``DistPlot``)."""
    res = _result(obj, key).results.sort_values("dist")
    ax = _ax(ax, (5, 0.35 * len(res) + 1.5))
    y = np.arange(len(res))
    ax.errorbar(
        res["dist"],
        y,
        xerr=[res["dist"] - res["ci_low"], res["ci_high"] - res["dist"]],
        fmt="none",
        ecolor="black",
        capsize=3,
        lw=1,
    )
    ax.scatter(res["dist"], y, color="red", zorder=3)
    ax.set_yticks(y, res.index)
    ax.set_xlabel("Dist.")
    ax.set_ylabel("Cell type")
    return ax


def fdr_dist_plot(
    obj,
    key: str = "scdist",
    sig_color: str = "orange",
    nonsig_color: str = "grey",
    sig_line_color: str = "blue",
    ax=None,
):
    """Distance vs -log10 FDR (``FDRDistPlot``); FDR via Benjamini–Hochberg."""
    res = _result(obj, key).results
    ax = _ax(ax)
    y = -np.log10(res["fdr"].to_numpy())
    x = res["dist"].to_numpy()
    ax.scatter(x, y, c=np.where(y > 1, sig_color, nonsig_color))
    for xi, yi, lab in zip(x, y, res.index):
        ax.annotate(str(lab), (xi, yi), textcoords="offset points", xytext=(3, 3), fontsize=8)
    ax.axhline(1, color=sig_line_color, ls="--")
    ax.set_xlabel("Estimated distance")
    ax.set_ylabel("-log10 FDR")
    return ax


def plot_betas(obj, cluster, key: str = "scdist", ax=None):
    """Per-PC condition effects for one cell type (``plotBetas``)."""
    v = _cluster_fit(_result(obj, key), cluster)
    ax = _ax(ax)
    k = np.arange(1, v.beta.size + 1)
    ax.vlines(k, 0, v.beta, color="black")
    ax.scatter(k, v.beta, color="purple", s=25, zorder=3)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("PC Dimension")
    ax.set_ylabel(r"$U\beta_k$")
    ax.set_title(str(cluster))
    return ax


def dist_genes(obj, cluster, key: str = "scdist", num_genes: int = 5, ax=None):
    """Genes driving the distance for one cell type (``distGenes``).

    Shows ``beta_hat`` (condition difference projected to gene space) and
    labels the ``num_genes`` most negative (blue) and most positive (red) genes.
    """
    res = _result(obj, key)
    v = _cluster_fit(res, cluster)
    bh = np.asarray(v.beta_hat)
    order = np.argsort(bh)
    low, high = order[:num_genes], order[::-1][:num_genes]
    ax = _ax(ax, (6, 2.5))
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.1, 0.1, bh.size)
    color = np.full(bh.size, "lightgrey", dtype=object)
    color[low], color[high] = "blue", "red"
    ax.scatter(bh, jitter, c=list(color), alpha=0.6, s=12)
    for i in np.concatenate([low, high]):
        ax.annotate(
            res.gene_names[i], (bh[i], jitter[i]), textcoords="offset points", xytext=(0, 6), fontsize=8, ha="center"
        )
    ax.set_yticks([])
    ax.set_xlabel("Condition difference")
    ax.set_title(str(cluster))
    return ax
