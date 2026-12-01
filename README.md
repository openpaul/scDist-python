# scdist

A Python port of [scDist](https://github.com/phillipnicol/scDist) (Nicol et al., *Nature Communications* 15, 7610, 2024,
[doi:10.1038/s41467-024-51649-3](https://doi.org/10.1038/s41467-024-51649-3)), which ranks cell types by how much
they change between two conditions. Patient-to-patient variability is handled with linear mixed models.

It works on AnnData objects, so it fits into a scanpy workflow. The results are checked against the original R
package (see [Validation](#validation-against-r)).

This is an unofficial port and is not affiliated with the original authors. Please cite the paper if you use it.

## LLM Note
This is a Claude Opus 5.5 port of the original scDist [https://github.com/phillipnicol/scDist](https://github.com/phillipnicol/scDist). 
It is verified against the original R code, but if you want to use the original R code, please refer to the original repository.

## Installation

Releases are published on GitHub only, not on PyPI.

```bash
pip install "scdist @ git+https://github.com/openpaul/scDist-python.git@v0.3.1"
```

With pixi (`pixi.toml`, or `[tool.pixi]` in `pyproject.toml`):

```toml
[pypi-dependencies]
scdist = { git = "https://github.com/openpaul/scDist-python", rev = "v0.3.1" }
```

Requires Python >= 3.11. Plotting needs matplotlib (the `scdist[plot]` extra).

## Usage

```python
import scanpy as sc
import scdist

# adata.X: normalised expression (e.g. log1p, or scaled / Pearson residuals)
# adata.obs: condition (two groups), patient/sample id and cell type annotation
scdist.tl.scdist(
    adata,
    fixed_effects="condition",  # first entry is the condition of interest; more columns = covariates
    clusters="cell_type",
    random_effects="patient",  # optional; one or more random intercepts
    reference="healthy",  # baseline group; otherwise the first level alphabetically
    d=20,  # number of PCs per cell type
)

adata.uns["scdist"]["results"]  # one row per cell type
scdist.to_obs(adata)  # adds obs["scdist_dist"]
sc.pl.umap(adata, color="scdist_dist")
scdist.pl.dist_plot(adata)
scdist.pl.fdr_dist_plot(adata)
scdist.pl.dist_genes(adata, "CD8 T")
```

The results table has these columns:

| column | meaning | R name |
|---|---|---|
| `dist`, `ci_low`, `ci_high` | posterior median and 95% interval of the distance | `Dist.`, `95% CI (low/upper)` |
| `pval`, `fdr` | Monte Carlo p-value and its Benjamini-Hochberg adjustment | `p.val` |
| `dist_sq_hat`, `dist_sq_se` | moment estimate of the squared distance and its standard error | `vals$D.hat`, `vals$D.se` |
| `contrast` | the comparison made, e.g. `disease vs healthy` | |

`adata.varm["scdist_beta_hat"]` holds the per-gene condition differences for each cell type (R `beta.hat`).
`scdist.get_result(adata)` returns all per-cell-type details. Without AnnData, use
`scdist.scdist_matrix(X, obs, ...)` with a cells x genes matrix (dense or sparse) and a pandas or polars
data frame.

The posterior draws and the p-value are Monte Carlo estimates. They are seeded with `random_state=0`
by default, and `n_post` / `n_mc` control the number of draws (1e4 / 1e5, as in R).

For Pearson residuals, remove undetected genes first (scanpy returns NaN for them) and preferably subset to
highly variable genes, as the paper does:

```python
sc.pp.filter_genes(adata, min_counts=1)
sc.experimental.pp.highly_variable_genes(adata, flavor="pearson_residuals", n_top_genes=2000, layer="raw")
adata = adata[:, adata.var["highly_variable"]].copy()
adata.layers["residuals"] = adata.layers["raw"].copy()
sc.experimental.pp.normalize_pearson_residuals(adata, layer="residuals")
scdist.tl.scdist(adata, "condition", "cell_type", "patient", layer="residuals")
```

Runtime is a few seconds per cell type: one cluster of 20,000 cells x 2,000 genes with `d=20` and a random
effect takes about 3 s on a laptop.

## Validation against R

`r-reference/` contains a pixi environment with R, lme4, lmerTest and ashr, plus the upstream `R/scDist.R`
(commit `a198d22`). The tests run both implementations on the same data and compare every intermediate step.

- PCA, per-PC coefficients, standard errors, Satterthwaite degrees of freedom and the ash mixture fit
  agree to about 1e-6 relative (machine precision without random effects, up to 1e-4 with two crossed random
  effects). The remaining gap comes from lme4's optimiser stopping slightly early. The Python fit reaches an
  equal or lower REML deviance.
- Posterior distance quantiles and p-values agree within Monte Carlo error. R and numpy use different random
  number generators, so these cannot be identical.

`notebooks/r_vs_python.ipynb` plots the two implementations side by side, including a README-scale simulation
(10 cell types, 1000 genes, 5000 cells).

```bash
uv run pytest                                              # uses the stored R outputs in tests/data
pixi run --manifest-path r-reference/pixi.toml test        # also re-runs R live
pixi run --manifest-path r-reference/pixi.toml regenerate  # rebuild tests/data from R
```

## Differences from the R package

Bugs found in the R code (`pixi run --manifest-path r-reference/pixi.toml bugs` reproduces them):

1. **Standard error of `D.hat`.** `pcDiff` uses `4*(b^2 - s^2)*s^2 + 2*s^2`. The variance of a squared
   normal estimate needs `2*s^4`, so `vals$D.se` is too large when s < 1 and too small when s > 1 (by about 2x
   at s = 3). Here `dist_sq_se` uses the corrected formula. The R value is kept as `dist_sq_se_r`.
   This does not affect the main results (distance, CI, p-value). The plug-in variance can be negative when
   some PCs are dominated by patient variation (large s). `dist_sq_se` is then NaN, where R reports 0.
2. **Numeric cluster labels.** `out$vals[[i]]` indexes by position when clusters are numbers. Labels 5 and 7
   give an unnamed list of length 7, and labels starting at 0 make `scDist()` fail. Here results are keyed by
   label.

Other notes:

- The PCA is an exact SVD (or a top-d eigendecomposition for large clusters) instead of irlba. PC signs are
  made deterministic.
- The condition must have two groups (or be numeric). With more levels, R silently tests only the second
  level against the first. Here it is an error, so subset to the two groups you want to compare.
- `scDist_tree`, `featureImportance` and `condition_v_celltype_distance` (Seurat and ggplot specific) are not
  ported. `sim_data` ports `simData`.

## Development

```bash
uv sync                       # environment incl. dev tools
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

To release, bump `version` in `pyproject.toml`, commit, then tag and push (`git tag vX.Y.Z && git push origin vX.Y.Z`).
CI builds the package and creates the GitHub release.

## License

MIT, as the original scDist package. See `LICENSE`.
