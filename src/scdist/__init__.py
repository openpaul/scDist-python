"""scdist – Python port of scDist (Nicol et al., Nature Communications 2024).

Identify perturbed cell types in single-cell RNA-seq while controlling for
sample-to-sample variability with linear mixed models.

* :func:`scdist.scdist` – run on an :class:`~anndata.AnnData` (scanpy style),
* :func:`scdist.scdist_matrix` – run on a cells x genes matrix + metadata,
* :mod:`scdist.pl` – plots (matplotlib),
* :func:`scdist.sim_data` – simulate data under the scDist model.
"""

from importlib.metadata import PackageNotFoundError, version

from . import pl, tl
from ._core import ClusterFit, ScDistResult, scdist_matrix
from .simulate import sim_data
from .tl import get_result, scdist, to_obs

try:
    __version__ = version("scdist")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "ClusterFit",
    "ScDistResult",
    "get_result",
    "pl",
    "scdist",
    "scdist_matrix",
    "sim_data",
    "tl",
    "to_obs",
]
