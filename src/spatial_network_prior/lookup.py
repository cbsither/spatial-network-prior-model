"""Lightweight production lookup — loads pre-computed Parquet, no heavy deps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cache import load_lookup_cache
from .schemas import LookupIndex


class SpatialPriorLookup:
    """Serve pre-computed Dirichlet priors from a cached Parquet table.

    This class requires only numpy, pandas, pydantic, and pyarrow — no GAM,
    no geopandas, no scipy.

    Examples
    --------
    >>> lookup = SpatialPriorLookup.from_cache("cache/v1")
    >>> prior = lookup.get_prior("Kenya")
    >>> prior["n_species_present"]
    224
    """

    def __init__(self, priors_df: pd.DataFrame, index: LookupIndex) -> None:
        self._priors = priors_df
        self._index = index

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_cache(cls, cache_dir: str | Path) -> "SpatialPriorLookup":
        """Load from a directory containing ``priors.parquet`` + ``index.json``."""
        priors_df, index = load_lookup_cache(cache_dir)
        return cls(priors_df, index)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def countries(self) -> list[str]:
        """Available country names."""
        return self._index.countries

    @property
    def species(self) -> list[str]:
        """Species list (column order of the alpha vector)."""
        return self._index.species

    @property
    def index(self) -> LookupIndex:
        """Cache metadata."""
        return self._index

    def get_alpha_vector(self, country: str) -> np.ndarray:
        """Raw Dirichlet alpha vector for *country*.

        Parameters
        ----------
        country : str
            Must be one of :attr:`countries`.

        Returns
        -------
        numpy.ndarray
            1-D array of length ``n_species``.
        """
        if country not in self._priors.index:
            raise KeyError(
                f"Country '{country}' not in cache. "
                f"Available: {self._priors.index.tolist()}"
            )
        return self._priors.loc[country].values

    def get_prior(self, country: str) -> dict:
        """Dirichlet prior summary for *country*.

        Returns
        -------
        dict
            Keys: ``country``, ``alpha``, ``probabilities``,
            ``n_species_present``, ``species``.
        """
        alpha = self.get_alpha_vector(country)
        probabilities = alpha / alpha.sum()
        n_present = int((alpha > self._index.alpha_prior).sum())

        return {
            "country": country,
            "alpha": alpha,
            "probabilities": probabilities,
            "n_species_present": n_present,
            "species": self._index.species,
        }

    def get_top_species(self, country: str, n: int = 20) -> pd.DataFrame:
        """Top *n* species by Dirichlet probability.

        Returns
        -------
        DataFrame
            Columns: ``Species``, ``Alpha``, ``Probability``.
        """
        alpha = self.get_alpha_vector(country)
        prob = alpha / alpha.sum()
        df = pd.DataFrame(
            {"Species": self._index.species, "Alpha": alpha, "Probability": prob}
        )
        return df.sort_values("Probability", ascending=False).head(n)
