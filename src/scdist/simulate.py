"""Simulation under the scDist model (port of ``simData`` / ``simCellType``)."""

from __future__ import annotations

import string

import numpy as np
import pandas as pd


def sim_cell_type(
    D: float,
    tau: float,
    G: int = 1000,
    N1: int = 5,
    N2: int = 5,
    J: int = 50,
    label: str = "A",
    my_pi: float = 0.9,
    rng: np.random.Generator | None = None,
):
    """Simulate one cell type; returns ``(Y cells x genes, meta DataFrame)``.

    As in R, the *first* ``N1`` patients get ``response = 1`` and are the
    unperturbed group; the last ``N2`` patients (``response = 0``) carry the
    shift ``beta_true`` with ``||beta_true|| = D``.
    """
    rng = rng or np.random.default_rng()
    z = rng.choice([1, 2], size=G, replace=True, p=[my_pi, 1 - my_pi])
    beta_true = np.where(z == 1, rng.normal(0, 0.1, G), rng.normal(0, 1, G))
    beta_true = D / np.sqrt(np.sum(beta_true**2)) * beta_true
    n_pat = N1 + N2
    omega = rng.normal(0, tau, size=(n_pat, G))
    y = np.repeat(omega, J, axis=0) + rng.normal(size=(n_pat * J, G))
    y[N1 * J :] += beta_true
    response = np.zeros(n_pat * J, dtype=int)
    response[: N1 * J] = 1
    patient = np.repeat(np.arange(1, n_pat + 1), J).astype(str)
    meta = pd.DataFrame({"response": response, "patient": pd.Categorical(patient), "clusters": label})
    return y, meta, beta_true


def sim_data(
    nct: int = 10,
    J: int = 50,
    N1: int = 5,
    N2: int = 5,
    G: int = 1000,
    tau: float = 0.5,
    random_state: int | np.random.Generator | None = None,
):
    """Port of ``scDist::simData``.

    Returns a dict with ``Y`` (cells x genes), ``meta`` and ``D_true``.
    The R ``nn`` argument is unused upstream and therefore omitted.
    """
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    Ys, metas, D_true = [], [], np.zeros(nct)
    for i in range(nct):
        D_true[i] = rng.exponential(1 / 0.05)
        y, meta, _ = sim_cell_type(
            D=D_true[i], tau=tau, G=G, N1=N1, N2=N2, J=int(rng.poisson(J)), label=string.ascii_lowercase[i], rng=rng
        )
        Ys.append(y)
        metas.append(meta)
    meta = pd.concat(metas, ignore_index=True)
    meta["patient"] = pd.Categorical(meta["patient"].astype(str))
    return {"Y": np.vstack(Ys), "meta": meta, "D_true": D_true}
