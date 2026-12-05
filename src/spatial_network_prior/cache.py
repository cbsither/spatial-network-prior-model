"""Generate and load the static prior cache.

Layout of a cache directory:

``priors.parquet``
    Long format, one row per (country, species), rows ordered by country and
    then by species as listed in the index.  Columns: ``country``,
    ``species``, ``in_checklist`` (recorded in that country), ``score``
    (proximity of the species' known range, in [0, 1]) and
    ``source_country`` (the most similar unit where the species is recorded;
    the country itself for checklist species).
``index.json``
    :class:`~spatial_network_prior.schemas.LookupIndex`: species and country
    order, fitted ``lam``/``gamma``, default ``epsilon``/``concentration`` and
    the validation summary.

The prior itself is assembled at query time by
:class:`~spatial_network_prior.lookup.SpatialPriorLookup`, so ``epsilon`` and
the concentration can be changed without retraining.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ._version import __version__
from .prediction import DEFAULT_MIN_WEIGHT, occurrence_scores
from .schemas import LookupIndex
from .similarity import ModelState, similarity_matrix


def cache_table(state: ModelState, *, model: str, aggregation: str,
                min_weight: float = DEFAULT_MIN_WEIGHT) -> pd.DataFrame:
    """Long-format table of checklist flags and scores for every country."""
    sims = similarity_matrix(state, model)
    presence = state.presence
    names = np.asarray(state.country_names, dtype=object)
    species = np.asarray(state.species_df.index, dtype=object)
    frames = []
    for q, country in enumerate(state.country_names):
        score, source = occurrence_scores(presence, sims[q], aggregation=aggregation, query_idx=q,
                                          min_weight=min_weight)
        src = np.where(source >= 0, names[np.clip(source, 0, None)], None)
        frames.append(pd.DataFrame({
            "country": country,
            "species": species,
            "in_checklist": presence[:, q],
            "score": score,
            "source_country": src,
        }))
    return pd.concat(frames, ignore_index=True)


def generate_lookup_cache(
    state: ModelState,
    output_dir: str | Path,
    *,
    model: str,
    aggregation: str,
    lam: float,
    gamma: float,
    epsilon: float,
    concentration: float | None,
    gam_n_splines: int,
    gam_r_squared: float | None = None,
    validation: dict | None = None,
    version: str = "v2",
    min_weight: float = DEFAULT_MIN_WEIGHT,
) -> Path:
    """Write ``priors.parquet`` and ``index.json`` into *output_dir*."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = cache_table(state, model=model, aggregation=aggregation, min_weight=min_weight)
    table.to_parquet(output_dir / "priors.parquet", index=False)
    species = [str(s) for s in state.species_df.index]
    index = LookupIndex(
        version=version,
        package_version=__version__,
        n_countries=len(state.country_names),
        n_species=len(species),
        species=species,
        countries=list(state.country_names),
        similarity_model=model,
        aggregation=aggregation,
        lam=lam,
        gamma=gamma,
        epsilon=epsilon,
        concentration=float(len(species) if concentration is None else concentration),
        gam_n_splines=gam_n_splines,
        gam_r_squared=gam_r_squared,
        validation=validation or {},
        created=datetime.now(timezone.utc).isoformat(),
    )
    (output_dir / "index.json").write_text(index.model_dump_json(indent=2), encoding="utf-8")
    return output_dir


def load_lookup_cache(cache_dir: str | Path) -> tuple[pd.DataFrame, LookupIndex]:
    """Load ``priors.parquet`` and ``index.json``, checking that they agree."""
    cache_dir = Path(cache_dir)
    index = LookupIndex.model_validate_json((cache_dir / "index.json").read_text(encoding="utf-8"))
    table = pd.read_parquet(cache_dir / "priors.parquet")
    expected = index.n_countries * index.n_species
    if len(table) != expected:
        raise ValueError(f"priors.parquet has {len(table)} rows, expected {expected}")
    countries = table["country"].to_numpy(dtype=object).reshape(index.n_countries, index.n_species)
    species = table["species"].to_numpy(dtype=object).reshape(index.n_countries, index.n_species)
    if not (countries == np.asarray(index.countries, dtype=object)[:, None]).all():
        raise ValueError("Country order in priors.parquet does not match index.json")
    if not (species == np.asarray(index.species, dtype=object)[None, :]).all():
        raise ValueError("Species order in priors.parquet does not match index.json")
    return table, index
