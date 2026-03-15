"""Spatial Network Prior Model — Dirichlet priors for mosquito species ID.

Public API
----------
SpatialPriorLookup   Lightweight production lookup (Parquet cache only).
SpatialPriorTrainer  Heavy retraining pipeline (requires ``[train]`` extras).
"""

from ._version import __version__
from .lookup import SpatialPriorLookup

__all__ = [
    "__version__",
    "SpatialPriorLookup",
    "SpatialPriorTrainer",
]


def __getattr__(name: str):
    """Lazy-import SpatialPriorTrainer to avoid pulling in heavy deps."""
    if name == "SpatialPriorTrainer":
        from .trainer import SpatialPriorTrainer

        return SpatialPriorTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
