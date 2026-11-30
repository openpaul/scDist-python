"""Build and execute ``notebooks/r_vs_python.ipynb``.

    uv run --group notebook python notebooks/build_comparison_notebook.py

Needs pixi (R environment in ``r-reference/``) for the live large-scale run.
"""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent

cells = [
    nbf.v4.new_markdown_cell(
        """# scDist: R vs Python, side by side

This notebook compares the Python port (`scdist`) with the upstream R package
[phillipnicol/scDist](https://github.com/phillipnicol/scDist) (vendored at commit `a198d22`).

1. **Reference scenarios** (`tests/data`): small datasets on which the upstream R code was run through
   `r-reference/run_scdist.R`. They cover random effects, no random effects, gene weights, irlba PCA,
   two crossed random effects with a covariate and a non-alphabetical reference level, and skipped clusters.
2. **README-scale simulation**: 10 cell types, 1000 genes, about 5000 cells, `d = 20`, default irlba PCA.
   Both implementations run live on the same data.

The deterministic steps (PCA, per-PC mixed models, Satterthwaite df, ash fit) are compared directly.
The stochastic outputs (posterior distance quantiles, Monte Carlo p-values) can only match up to
Monte Carlo error, because R and numpy use different random number generators."""
    ),
    nbf.v4.new_code_cell(
        """import sys, json, time, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "tests"))
from r_bridge import SCENARIOS, Scenario, load_reference, make_dataset, scenario_meta, scenario_weights, write_inputs, R_DIR, pixi_executable
import scdist
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("scdist", scdist.__version__)
print("R side:", load_reference("re_basic")["versions"])"""
    ),
    nbf.v4.new_markdown_cell(
        "## 1. Reference scenarios\n\nRun Python on every scenario with the same draw counts as the R references (2e5 posterior, 1e6 Monte Carlo)."
    ),
    nbf.v4.new_code_cell(
        """def run_py(sc, n_post=200_000, n_mc=1_000_000, seed=0):
    Y, meta = make_dataset(sc.dataset)
    meta = scenario_meta(sc, meta)
    return scdist.scdist_matrix(Y, meta, sc.fixed, sc.clusters, sc.random or None, d=sc.d,
        truncate=sc.truncate, min_cells=sc.min_cells,
        weights=scenario_weights(Y.shape[1]) if sc.weights else None,
        n_post=n_post, n_mc=n_mc, random_state=seed)

import warnings
rows, per_pc = [], []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    py_runs = {name: run_py(sc) for name, sc in SCENARIOS.items()}
for name, sc in SCENARIOS.items():
    ref, py = load_reference(name), py_runs[name]
    for ct, rv in ref["clusters"].items():
        pv = py.vals[ct]
        sign = np.sign(np.sum(np.asarray(rv["loadings"]) * pv.loadings, axis=0))
        for k in range(len(pv.beta)):
            per_pc.append(dict(scenario=name, cluster=ct, pc=k + 1,
                beta_R=np.atleast_1d(rv["beta"])[k], beta_py=pv.beta[k] * sign[k],
                se_R=np.atleast_1d(rv["beta_sd"])[k], se_py=pv.beta_sd[k],
                df_R=np.atleast_1d(rv["dfs"])[k], df_py=pv.dfs[k]))
        rows.append(dict(scenario=name, cluster=ct,
            dist_R=rv["ref_D_med"], dist_py=pv.dist_post_med,
            lo_R=rv["ref_D_lb"], lo_py=pv.dist_post_lb, hi_R=rv["ref_D_ub"], hi_py=pv.dist_post_ub,
            p_R=rv["ref_p_sum"], p_py=pv.p_sum,
            Dsq_R=rv["D_hat"], Dsq_py=pv.dist_sq_hat))
pcs = pd.DataFrame(per_pc); cl = pd.DataFrame(rows)
cl.round(5)"""
    ),
    nbf.v4.new_markdown_cell("### Per-PC statistics (deterministic): coefficient, standard error, Satterthwaite df"),
    nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for j, (q, lab) in enumerate([("beta", "coefficient β_k"), ("se", "std. error"), ("df", "degrees of freedom")]):
    ax = axes[0, j]
    for name, g in pcs.groupby("scenario"):
        ax.scatter(g[f"{q}_R"], g[f"{q}_py"], s=14, label=name, alpha=0.8)
    lim = [pcs[[f"{q}_R", f"{q}_py"]].min().min(), pcs[[f"{q}_R", f"{q}_py"]].max().max()]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xlabel(f"R  {lab}"); ax.set_ylabel(f"Python  {lab}")
    if q == "df": ax.set_xscale("log"); ax.set_yscale("log")
    ax = axes[1, j]
    rel = np.abs(pcs[f"{q}_py"] - pcs[f"{q}_R"]) / np.maximum(np.abs(pcs[f"{q}_R"]), 1e-12)
    for name in SCENARIOS:
        m = pcs.scenario == name
        ax.scatter(np.full(m.sum(), list(SCENARIOS).index(name)) + np.random.default_rng(0).uniform(-.2, .2, m.sum()),
                   np.maximum(rel[m], 1e-17), s=10)
    ax.set_yscale("log"); ax.set_xticks(range(len(SCENARIOS)), list(SCENARIOS), rotation=35, ha="right")
    ax.set_ylabel(f"|rel. diff|  {lab}"); ax.axhline(1e-4, color="grey", ls=":", lw=0.8)
axes[0, 0].legend(fontsize=7)
fig.suptitle("Per-PC model fits: Python vs R (top), relative differences (bottom)")
fig.tight_layout()"""
    ),
    nbf.v4.new_markdown_cell(
        """Without random effects (`lm_basic`) the results agree to machine precision.
With random effects the remaining differences (≲1e-6, up to about 1e-4 with two crossed random effects)
come from lme4's optimizer: it stops slightly before the REML optimum. The Python fit reaches an
equal or lower REML deviance in every case checked (see `tests/test_r_reference.py`)."""
    ),
    nbf.v4.new_markdown_cell("### Distances and p-values (stochastic outputs)"),
    nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2, 1]})
ax = axes[0]
lab = [f"{s}:{c}" for s, c in zip(cl.scenario, cl.cluster)]
x = np.arange(len(cl))
ax.errorbar(x - 0.15, cl.dist_R, yerr=[cl.dist_R - cl.lo_R, cl.hi_R - cl.dist_R], fmt="o", color="tab:blue", capsize=3, label="R (upstream)")
ax.errorbar(x + 0.15, cl.dist_py, yerr=[cl.dist_py - cl.lo_py, cl.hi_py - cl.dist_py], fmt="s", color="tab:orange", capsize=3, label="Python")
ax.set_xticks(x, lab, rotation=45, ha="right"); ax.set_ylabel("distance (posterior median, 95% CI)")
ax.legend(); ax.set_title("Posterior distance per cell type")
ax = axes[1]
ax.scatter(cl.p_R, cl.p_py, color="tab:purple")
ax.plot([1e-6, 1], [1e-6, 1], color="black", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("R p-value (1e6 MC draws)"); ax.set_ylabel("Python p-value (1e6 MC draws)")
ax.set_title("Monte Carlo p-values")
fig.tight_layout()"""
    ),
    nbf.v4.new_markdown_cell(
        """## 2. README-scale simulation, both implementations run live

This uses the setting of the upstream README demo: `simData(nct = 10, N1 = 5, N2 = 5)` with 1000 genes, about 50 cells
per patient and cell type, and `d = 20`. R uses its default `irlba` PCA and the default 1e4/1e5 draws, as a user
would run it. Python uses its defaults."""
    ),
    nbf.v4.new_code_cell(
        """sim = scdist.sim_data(nct=10, N1=5, N2=5, G=1000, random_state=1126490984)
Y, meta = sim["Y"], sim["meta"].astype({"clusters": str})
print(Y.shape)
sc = Scenario("readme", "readme", ["response"], clusters="clusters", random=["patient"], d=20,
              pca="irlba", numeric=["response"])
tmp = Path(tempfile.mkdtemp())
write_inputs(tmp / "in", sc, Y, meta, n_post_ref=10_000, n_mc_ref=100_000)
import subprocess
t0 = time.time()
subprocess.run([pixi_executable(), "run", "--manifest-path", str(R_DIR / "pixi.toml"), "Rscript",
                str(R_DIR / "run_scdist.R"), str(tmp / "in"), str(tmp / "out.json")], check=True, capture_output=True)
t_r = time.time() - t0  # includes the harness' extra refits and reference draws
ref = json.loads((tmp / "out.json").read_text())
t0 = time.time()
res = scdist.scdist_matrix(Y, meta, "response", "clusters", "patient", d=20)
t_py = time.time() - t0
print(f"R harness: {t_r:.1f}s (incl. extra reference computations), Python: {t_py:.1f}s")"""
    ),
    nbf.v4.new_code_cell(
        """r = pd.DataFrame(ref["results"]).set_index("cluster")
cmp = pd.DataFrame({"D_true": sim["D_true"]}, index=list("abcdefghij"))
cmp = cmp.join(r.add_suffix("_R")).join(res.results[["dist", "ci_low", "ci_high", "pval"]].add_suffix("_py"))
beta_rel = {ct: np.max(np.abs(np.abs(res.vals[ct].beta) - np.abs(np.atleast_1d(rv["beta"]))) / np.abs(rv["beta"]))
            for ct, rv in ref["clusters"].items()}
df_rel = {ct: np.max(np.abs(res.vals[ct].dfs - np.atleast_1d(rv["dfs"])) / np.atleast_1d(rv["dfs"]))
          for ct, rv in ref["clusters"].items()}
cmp["max_rel_diff_beta"] = pd.Series(beta_rel); cmp["max_rel_diff_df"] = pd.Series(df_rel)
cmp.round(4)"""
    ),
    nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
order = cmp.sort_values("D_true").index
x = np.arange(len(order)); c = cmp.loc[order]
ax.errorbar(x - 0.15, c.dist_R, yerr=[c.dist_R - c.ci_low_R, c.ci_high_R - c.dist_R], fmt="o", capsize=3, label="R (upstream)")
ax.errorbar(x + 0.15, c.dist_py, yerr=[c.dist_py - c.ci_low_py, c.ci_high_py - c.dist_py], fmt="s", capsize=3, label="Python")
ax.scatter(x, c.D_true, marker="x", color="black", zorder=4, label="true D")
ax.set_xticks(x, order); ax.set_xlabel("cell type"); ax.set_ylabel("distance"); ax.legend(); ax.set_title("DistPlot: R vs Python")
ax = axes[1]
ax.scatter(-np.log10(cmp.pval_R), -np.log10(cmp.pval_py))
m = -np.log10(1 / 100_001) + 0.2
ax.plot([0, m], [0, m], color="black", lw=0.8)
for ct in cmp.index: ax.annotate(ct, (-np.log10(cmp.pval_R[ct]), -np.log10(cmp.pval_py[ct])), xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("R  -log10 p"); ax.set_ylabel("Python  -log10 p"); ax.set_title("p-values (1e5 MC draws each)")
fig.tight_layout()"""
    ),
    nbf.v4.new_markdown_cell(
        """On this dataset R uses iterative irlba PCA (tolerance 1e-5) and Python uses an exact SVD, so the trailing PCs
of clusters with no signal can be rotated slightly differently between the two. Even so, the distances and CIs
agree within Monte Carlo error.

## 3. Issues found in the upstream R code

See the README section *Differences from and bugs in the R package* and `r-reference/bug_repros.R` (`pixi run bugs`)."""
    ),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = HERE / "r_vs_python.ipynb"
ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, out)
print("wrote", out)
