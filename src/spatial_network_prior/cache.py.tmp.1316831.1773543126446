"""Generate and load the static Dirichlet-prior lookup cache."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .schemas import LookupIndex
from .similarity import ModelState


def generate_lookup_cache(
    state: ModelState,
    output_dir: str | Path,
    *,
    alpha_prior: float = 1.0,
    version: str = "v1",
    gam_r_squared: float | None = None,
) -> Path:
    """Compute Dirichlet alphas for every country and write to disk.

    Writes two files into *output_dir*:
    - ``priors.parquet`` — one row per country, one column per species.
    - ``index.json``   — :class:`LookupIndex` metadata.

    Parameters
    ----------
    state : ModelState
        Fitted model state (must include a trained GAM).
    output_dir : path-like
        Directory to write into (created if necessary).
    alpha_prior : float
        Base Dirichlet pseudocount.
    version : str
        Version label stored in the index.
    gam_r_squared : float, optional
        GAM R-squared value for metadata.

    Returns
    -------
    Path
        The *output_dir* path.
    """
    from .prediction import predict_species_distribution

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    species_names = list(state.species_df.index)
    rows: dict[str, np.ndarray] = {}

    for country in state.country_names:
        pred = predict_species_distribution(
            country, state, model="gam", alpha_prior=alpha_prior
        )
        rows[country] = pred["alpha"]

    # Build DataFrame: countries as rows, species as columns
    priors_df = pd.DataFrame(rows, index=species_names).T
    priors_df.index.name = "country"
    priors_df.to_parquet(output_dir / "priors.parquet")

    index = LookupIndex(
        version=version,
        n_countries=len(state.country_names),
        n_species=len(species_names),
        species=species_names,
        countries=list(state.country_names),
        alpha_prior=alpha_prior,
        gam_r_squared=gam_r_squared,
        created=datetime.now(timezone.utc).isoformat(),
    )
    (output_dir / "index.json").write_text(index.model_dump_json(indent=2))

    return output_dir


def load_lookup_cache(cache_dir: str | Path) -> tuple[pd.DataFrame, LookupIndex]:
    """Load a previously generated cache.

    Parameters
    ----------
    cache_dir : path-like
        Directory containing ``priors.parquet`` and ``index.json``.

    Returns
    -------
    priors_df : DataFrame
        Countries (rows) x species (columns) of Dirichlet alpha values.
    index : LookupIndex
        Cache metadata.
    """
    cache_dir = Path(cache_dir)
    index = LookupIndex.model_validate_json(
        (cache_dir / "index.json").read_text()
    )
    priors_df = pd.read_parquet(cache_dir / "priors.parquet")
    return priors_df, index
