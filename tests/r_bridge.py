"""Shared helpers for comparing the Python port with the upstream R code.

Datasets are generated in Python (the R and numpy RNGs cannot be matched),
written losslessly (raw float64) for R, and the R harness
``r-reference/run_scdist.R`` dumps all intermediate quantities to JSON.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R_DIR = ROOT / "r-reference"
DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
def _simulate(rng, cell_types, G, n_pat, cells_per_pat, tau, conditions, extra=None):
    """Random-intercept model per cell type; returns (Y cells x genes, meta)."""
    Ys, metas = [], []
    for ct, D in cell_types.items():
        beta = rng.normal(size=G) * (rng.random(G) < 0.2)
        if np.any(beta) and D > 0:
            beta *= D / np.linalg.norm(beta)
        else:
            beta[:] = 0
        mu = rng.normal(0, 2, size=G)
        for p in range(n_pat):
            cond = conditions[p % len(conditions)]
            shift = beta * conditions.index(cond) / max(len(conditions) - 1, 1)
            J = int(cells_per_pat[ct] if isinstance(cells_per_pat, dict) else rng.poisson(cells_per_pat)) or 1
            omega = rng.normal(0, tau, size=G)
            Y = mu + shift + omega + rng.normal(size=(J, G))
            meta = {"cell_type": [ct] * J, "condition": [cond] * J, "patient": [f"p{p:02d}"] * J}
            if extra is not None:
                for k, v in extra(rng, p, J).items():
                    meta[k] = v
                    if k == "batch_num":
                        Y = Y + np.outer(v, rng.normal(0, 0.3, size=G))
            Ys.append(Y)
            metas.append(pd.DataFrame(meta))
    Y = np.vstack(Ys).astype(np.float32).astype(np.float64)  # float32-exact -> compact fixtures
    return Y, pd.concat(metas, ignore_index=True)


def make_dataset(name: str):
    """Load the committed dataset ``name`` (or simulate it if missing)."""
    npz = DATA_DIR / f"dataset_{name}.npz"
    if npz.exists():
        Y = np.load(npz)["Y"].astype(np.float64)
        meta = pd.read_csv(DATA_DIR / f"dataset_{name}.csv", dtype=str, keep_default_na=False)
        if "batch_num" in meta:
            meta["batch_num"] = meta["batch_num"].astype(float)
        return Y, meta
    return simulate_dataset(name)


def save_dataset(name: str) -> None:
    Y, meta = simulate_dataset(name)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_DIR / f"dataset_{name}.npz", Y=Y.astype(np.float32))
    meta.to_csv(DATA_DIR / f"dataset_{name}.csv", index=False)


def simulate_dataset(name: str):
    rng = np.random.default_rng({"sim": 11, "complex": 22, "edge": 33}[name])
    if name == "sim":
        return _simulate(
            rng, {"A": 8.0, "B": 3.0, "C": 0.0}, G=60, n_pat=8, cells_per_pat=30, tau=0.5, conditions=["0", "1"]
        )
    if name == "complex":

        def extra(rng, p, J):
            return {"batch_num": rng.normal(size=J).round(3), "lane": [f"L{(p + i) % 3}" for i in range(J)]}

        return _simulate(
            rng,
            {"T": 6.0, "NK": 2.0},
            G=50,
            n_pat=9,
            cells_per_pat=25,
            tau=0.7,
            conditions=["ctrl", "stim"],
            extra=extra,
        )
    if name == "edge":
        Y, meta = _simulate(
            rng,
            {"big": 5.0, "tiny": 5.0, "mono": 5.0},
            G=40,
            n_pat=6,
            cells_per_pat={"big": 30, "tiny": 2, "mono": 30},
            tau=0.3,
            conditions=["0", "1"],
        )
        # "mono" only observed in one condition -> skipped by check_effects
        meta.loc[meta.cell_type == "mono", "condition"] = "0"
        return Y, meta
    raise KeyError(name)


@dataclass
class Scenario:
    name: str
    dataset: str
    fixed: list[str]
    clusters: str = "cell_type"
    random: list[str] = field(default_factory=list)
    d: int = 10
    truncate: bool = False
    min_cells: int = 20
    weights: bool = False
    pca: str = "exact"
    numeric: list[str] = field(default_factory=list)
    factors: dict[str, list[str]] = field(default_factory=dict)
    seed: int = 1


SCENARIOS = {
    s.name: s
    for s in [
        Scenario("re_basic", "sim", ["condition"], random=["patient"], numeric=["condition"]),
        Scenario("lm_basic", "sim", ["condition"], numeric=["condition"], truncate=True),
        Scenario("re_weights", "sim", ["condition"], random=["patient"], numeric=["condition"], weights=True),
        Scenario("re_irlba", "sim", ["condition"], random=["patient"], numeric=["condition"], pca="irlba"),
        Scenario(
            "two_re_covariate",
            "complex",
            ["condition", "batch_num"],
            random=["patient", "lane"],
            numeric=["batch_num"],
            factors={"condition": ["stim", "ctrl"]},  # non-alphabetical reference
            d=8,
        ),
        Scenario("edge", "edge", ["condition"], random=["patient"], d=6),
    ]
}


def scenario_weights(G: int) -> np.ndarray:
    return np.linspace(0.2, 2.0, G)


def scenario_meta(sc: Scenario, meta: pd.DataFrame) -> pd.DataFrame:
    """Metadata with the dtypes Python should use (mirrors what R sees)."""
    meta = meta.copy()
    for c in sc.numeric:
        meta[c] = meta[c].astype(float)
    for c, levels in sc.factors.items():
        meta[c] = pd.Categorical(meta[c], categories=levels)
    return meta


# ---------------------------------------------------------------------------
# running R
# ---------------------------------------------------------------------------
def pixi_executable() -> str | None:
    exe = shutil.which("pixi") or os.path.expanduser("~/.local/bin/pixi")
    return exe if exe and os.path.exists(exe) else None


def write_inputs(path: Path, sc: Scenario, Y: np.ndarray, meta: pd.DataFrame, n_post_ref: int, n_mc_ref: int):
    path.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(Y, dtype="<f8").tofile(path / "X.bin")
    meta.to_csv(path / "meta.csv", index=False)
    cfg = dict(
        fixed=sc.fixed,
        random=sc.random,
        clusters=sc.clusters,
        d=sc.d,
        truncate=sc.truncate,
        min_cells=sc.min_cells,
        pca=sc.pca,
        seed=sc.seed,
        n_genes=int(Y.shape[1]),
        n_cells=int(Y.shape[0]),
        numeric=sc.numeric,
        factors=sc.factors,
        weights=sc.weights,
        n_post_ref=n_post_ref,
        n_mc_ref=n_mc_ref,
    )
    if sc.weights:
        np.ascontiguousarray(scenario_weights(Y.shape[1]), dtype="<f8").tofile(path / "weights.bin")
    (path / "config.json").write_text(json.dumps(cfg))


def run_r(sc: Scenario, workdir: Path, n_post_ref: int = 200_000, n_mc_ref: int = 1_000_000) -> dict:
    pixi = pixi_executable()
    if pixi is None:
        raise RuntimeError("pixi not found")
    Y, meta = make_dataset(sc.dataset)
    inp = workdir / f"{sc.name}_in"
    write_inputs(inp, sc, Y, meta, n_post_ref, n_mc_ref)
    out = workdir / f"{sc.name}.json"
    subprocess.run(
        [
            pixi,
            "run",
            "--manifest-path",
            str(R_DIR / "pixi.toml"),
            "Rscript",
            str(R_DIR / "run_scdist.R"),
            str(inp),
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.read_text())


def load_reference(name: str) -> dict:
    return json.loads((DATA_DIR / f"{name}.json").read_text())
