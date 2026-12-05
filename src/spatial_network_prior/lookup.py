"""Lightweight production lookup: loads the Parquet cache, no heavy dependencies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cache import load_lookup_cache
from .prediction import mixture_prior
from .schemas import LookupIndex


class SpatialPriorLookup:
    """Serve geographic Dirichlet priors from a cache directory.

    Requires only numpy, pandas, pydantic and pyarrow.

    Examples
    --------
    >>> lookup = SpatialPriorLookup.from_cache("cache/v2")
    >>> prior = lookup.get_prior("Kenya")
    >>> prior["n_species_present"]          # species recorded in Kenya
    224
    >>> round(float(prior["probabilities"][prior["in_checklist"]].sum()), 2)
    0.95
    >>> p = lookup.get_prior("Kenya", epsilon=0.2)["probabilities"]
    >>> round(float(p.sum()), 6)
    1.0
    """

    def __init__(self, table: pd.DataFrame, index: LookupIndex) -> None:
        self._index = index
        shape = (index.n_countries, index.n_species)
        self._checklist = table["in_checklist"].to_numpy(dtype=bool).reshape(shape)
        self._score = table["score"].to_numpy(dtype=float).reshape(shape)
        self._source = table["source_country"].to_numpy(dtype=object).reshape(shape)
        self._row = {c: i for i, c in enumerate(index.countries)}

    @classmethod
    def from_cache(cls, cache_dir: str | Path) -> "SpatialPriorLookup":
        """Load from a directory containing ``priors.parquet`` and ``index.json``."""
        table, index = load_lookup_cache(cache_dir)
        return cls(table, index)

    # ------------------------------------------------------------------
    @property
    def countries(self) -> list[str]:
        """Available country (unit) names."""
        return self._index.countries

    @property
    def species(self) -> list[str]:
        """Species, in the order of every returned vector."""
        return self._index.species

    @property
    def index(self) -> LookupIndex:
        """Cache metadata, including fitted parameters and validation summary."""
        return self._index

    def _row_of(self, country: str) -> int:
        try:
            return self._row[country]
        except KeyError:
            raise KeyError(f"Country '{country}' not in cache. Available: {self.countries}") from None

    def get_prior(self, country: str, *, epsilon: float | None = None,
                  concentration: float | None = None) -> dict:
        """Dirichlet prior for *country*.

        Parameters
        ----------
        epsilon : float, optional
            Probability mass on species not recorded in *country*.  The
            default comes from ``index.epsilon``.  Use a larger value for
            poorly surveyed countries.
        concentration : float, optional
            Dirichlet total concentration (default ``index.concentration``).
            It does not affect ``probabilities``.

        Returns
        -------
        dict
            ``country``, ``alpha``, ``probabilities``, ``species``,
            ``in_checklist``, ``n_species_present`` (species recorded in the
            country), ``score``, ``source_country``, ``epsilon``,
            ``concentration``.
        """
        r = self._row_of(country)
        eps = self._index.epsilon if epsilon is None else epsilon
        conc = self._index.concentration if concentration is None else concentration
        prior = mixture_prior(self._checklist[r], self._score[r], lam=self._index.lam,
                              gamma=self._index.gamma, epsilon=eps, concentration=conc)
        return {
            "country": country,
            "alpha": prior["alpha"],
            "probabilities": prior["probabilities"],
            "species": self._index.species,
            "in_checklist": self._checklist[r].copy(),
            "n_species_present": int(self._checklist[r].sum()),
            "score": self._score[r].copy(),
            "source_country": self._source[r].copy(),
            "epsilon": prior["epsilon"],
            "concentration": prior["concentration"],
        }

    def get_alpha_vector(self, country: str, **kwargs) -> np.ndarray:
        """Dirichlet alpha vector for *country* (keyword arguments as in :meth:`get_prior`)."""
        return self.get_prior(country, **kwargs)["alpha"]

    def get_top_species(self, country: str, n: int = 20, **kwargs) -> pd.DataFrame:
        """Top *n* species by prior probability.

        Columns: ``Species``, ``Probability``, ``Alpha``, ``In_Checklist``,
        ``Score``, ``Source_Country``.
        """
        p = self.get_prior(country, **kwargs)
        df = pd.DataFrame({
            "Species": p["species"],
            "Probability": p["probabilities"],
            "Alpha": p["alpha"],
            "In_Checklist": p["in_checklist"],
            "Score": p["score"],
            "Source_Country": p["source_country"],
        })
        return df.sort_values("Probability", ascending=False, kind="stable").head(n)
