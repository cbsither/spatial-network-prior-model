"""ARGMAX species distribution prediction and top-species extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .similarity import ModelState, predict_similarity


def predict_species_distribution(
    country: str,
    state: ModelState,
    *,
    model: str = "gam",
    alpha_prior: float = 1.0,
    min_similarity: float = 0.0,
) -> dict:
    """Predict a Dirichlet prior over all species for *country* (ARGMAX).

    For each species the maximum predicted similarity to any country where
    that species is recorded is used as the concentration boost.  Species
    present in *country* always receive similarity = 1.

    Parameters
    ----------
    country : str
        Query country name.
    state : ModelState
        Fitted model state bundle.
    model : str
        Similarity model (``'gam'``, ``'adjacency'``, ``'network'``,
        ``'observed'``).
    alpha_prior : float
        Base Dirichlet pseudocount for every species.
    min_similarity : float
        Floor applied to max-similarity values.

    Returns
    -------
    dict
        Keys: ``alpha``, ``probabilities``, ``species``, ``max_similarity``,
        ``source_country``, ``in_query_country``, ``model``, ``query_country``.
    """
    if country not in state.country_names:
        raise ValueError(f"Country '{country}' not found in dataset")

    country_idx = state.country_names.index(country)
    similarities = predict_similarity(country_idx, state, model=model)

    species_matrix = state.species_df.values
    n_species = species_matrix.shape[0]

    max_similarities = np.zeros(n_species)
    source_countries = np.empty(n_species, dtype=object)
    in_query_country = species_matrix[:, country_idx] > 0

    for s in range(n_species):
        present_in = species_matrix[s, :] > 0
        if present_in.any():
            sims = similarities[present_in]
            max_similarities[s] = sims.max()
            source_countries[s] = state.country_names[
                np.where(present_in)[0][sims.argmax()]
            ]
        else:
            source_countries[s] = None

    max_similarities = np.maximum(max_similarities, min_similarity)
    alpha = alpha_prior + max_similarities
    probabilities = alpha / alpha.sum()

    return {
        "alpha": alpha,
        "probabilities": probabilities,
        "species": list(state.species_df.index),
        "max_similarity": max_similarities,
        "source_country": source_countries,
        "in_query_country": in_query_country,
        "model": model,
        "query_country": country,
    }


def get_top_species(prediction: dict, n: int = 20, min_prob: float = 0.0) -> pd.DataFrame:
    """Return the *n* most-probable species from a prediction.

    Parameters
    ----------
    prediction : dict
        Output of :func:`predict_species_distribution`.
    n : int
        Number of species to return.
    min_prob : float
        Minimum probability threshold.

    Returns
    -------
    DataFrame
        Columns: ``Species``, ``Probability``, ``Alpha``,
        ``Max_Similarity``, ``Source_Country``, ``In_Query_Country``.
    """
    df = pd.DataFrame(
        {
            "Species": prediction["species"],
            "Probability": prediction["probabilities"],
            "Alpha": prediction["alpha"],
            "Max_Similarity": prediction["max_similarity"],
            "Source_Country": prediction["source_country"],
            "In_Query_Country": prediction["in_query_country"],
        }
    )
    df = df[df["Probability"] >= min_prob]
    return df.sort_values("Probability", ascending=False).head(n)
