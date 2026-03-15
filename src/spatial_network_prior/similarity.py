"""Jaccard similarity computation and GAM-based similarity prediction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ModelState:
    """Bundles the seven pieces of state needed for prediction.

    Replaces the global variables used in the prediction notebook.
    """

    species_df: pd.DataFrame
    country_names: list[str]
    adj_matrix: np.ndarray
    geo_dist_matrix: np.ndarray
    network_dist_matrix: np.ndarray
    jaccard_matrix: np.ndarray
    gam_model: object = field(repr=False)


def jaccard_similarity_matrix(species_df: pd.DataFrame) -> np.ndarray:
    """Pairwise Jaccard similarity between all countries.

    Parameters
    ----------
    species_df : DataFrame
        Species (rows) x countries (columns), presence > 0.

    Returns
    -------
    numpy.ndarray
        Symmetric n_countries x n_countries Jaccard matrix.
    """
    n = species_df.shape[1]
    matrix = np.zeros((n, n))
    values = species_df.values  # shape (n_species, n_countries)

    for i in range(n):
        set_i = set(np.where(values[:, i] > 0)[0])
        for j in range(i, n):
            set_j = set(np.where(values[:, j] > 0)[0])
            union = len(set_i | set_j)
            jac = len(set_i & set_j) / union if union > 0 else 0.0
            matrix[i, j] = jac
            matrix[j, i] = jac

    return matrix


def predict_similarity(
    country_idx: int,
    state: ModelState,
    model: str = "gam",
) -> np.ndarray:
    """Predict similarity between a query country and all others.

    Parameters
    ----------
    country_idx : int
        Index of the query country.
    state : ModelState
        Fitted model state.
    model : str
        ``'gam'``, ``'adjacency'``, ``'network'``, or ``'observed'``.

    Returns
    -------
    numpy.ndarray
        Predicted similarity to every country (self-similarity = 1).
    """
    n = len(state.country_names)

    if model == "gam":
        distances = state.geo_dist_matrix[country_idx, :].reshape(-1, 1)
        similarities = state.gam_model.predict(distances)
        similarities = np.clip(similarities, 0, 1)
        similarities[country_idx] = 1.0

    elif model == "adjacency":
        similarities = state.adj_matrix[country_idx, :].astype(float)
        similarities[country_idx] = 1.0

    elif model == "network":
        distances = state.network_dist_matrix[country_idx, :]
        similarities = np.zeros(n)
        connected = np.isfinite(distances)
        similarities[connected] = 1.0 / (1.0 + distances[connected])
        similarities[country_idx] = 1.0

    elif model == "observed":
        similarities = state.jaccard_matrix[country_idx, :]

    else:
        raise ValueError(f"Unknown model: {model}")

    return similarities
