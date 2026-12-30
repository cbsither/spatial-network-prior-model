"""Jaccard similarity, distance-similarity GAMs, and similarity prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

#: Similarity models understood by :func:`predict_similarity`.
SIMILARITY_MODELS = ("gam", "gam_network", "adjacency", "network", "observed")

DEFAULT_SPLINE_CANDIDATES = tuple(range(5, 30))
NETWORK_HOPS_SPLINES = 8


@dataclass
class ModelState:
    """Everything needed to compute similarities and priors.

    ``species_df`` is species (rows) x units (columns), binary, with columns
    in the same order as ``country_names`` and the matrices.
    """

    species_df: pd.DataFrame
    country_names: list[str]
    adj_matrix: np.ndarray
    geo_dist_matrix: np.ndarray
    network_dist_matrix: np.ndarray
    jaccard_matrix: np.ndarray
    gam_model: object = field(repr=False)
    network_gam_model: Optional[object] = field(default=None, repr=False)

    @property
    def presence(self) -> np.ndarray:
        """Boolean species x units presence matrix."""
        return self.species_df.to_numpy() > 0


def jaccard_similarity_matrix(species) -> np.ndarray:
    """Pairwise Jaccard similarity between units (columns).

    |A ∩ B| / |A ∪ B| for every pair of species sets, computed with exact
    integer counts via matrix products.  Units without records get 0.
    """
    p = (np.asarray(species) > 0).astype(np.float64)
    inter = p.T @ p
    n = np.diag(inter)
    union = n[:, None] + n[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def pair_index(n: int, active: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Upper-triangle pair indices, optionally restricted to *active* units."""
    i, j = np.triu_indices(n, k=1)
    if active is not None:
        keep = active[i] & active[j]
        i, j = i[keep], j[keep]
    return i, j


def network_features(geo_dist: np.ndarray, network_dist: np.ndarray) -> np.ndarray:
    """Stack ``[distance_km, connected, hops_if_connected]`` along a final axis."""
    connected = np.isfinite(network_dist)
    hops = np.where(connected, network_dist, 0.0)
    return np.stack([geo_dist, connected.astype(float), hops], axis=-1)


def fit_distance_gam(geo_dist, jaccard, n_splines: int, active=None):
    """LinearGAM of Jaccard similarity on great-circle distance.

    The smoothing parameter is chosen by GCV over pygam's default grid.
    Pairs involving inactive units (no records) are left out.
    """
    from pygam import LinearGAM, s

    i, j = pair_index(geo_dist.shape[0], active)
    X = geo_dist[i, j].reshape(-1, 1)
    y = jaccard[i, j]
    return LinearGAM(s(0, n_splines=n_splines)).gridsearch(X, y, progress=False)


def fit_network_gam(geo_dist, network_dist, jaccard, n_splines: int, active=None,
                    n_splines_hops: int = NETWORK_HOPS_SPLINES):
    """LinearGAM with distance and border-network terms.

    ``J ~ s(distance) + connected + s(hops, by=connected)``.  The hops smooth
    applies only to pairs joined by a land path.
    """
    from pygam import LinearGAM, l, s

    i, j = pair_index(geo_dist.shape[0], active)
    X = network_features(geo_dist, network_dist)[i, j]
    y = jaccard[i, j]
    terms = s(0, n_splines=n_splines) + l(1) + s(2, by=1, n_splines=n_splines_hops)
    return LinearGAM(terms).gridsearch(X, y, progress=False)


def gam_r_squared(gam, X: np.ndarray, y: np.ndarray) -> float:
    """R² of GAM predictions clipped to [0, 1]."""
    pred = np.clip(gam.predict(X), 0, 1)
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def gam_fit_stats(gam, X: np.ndarray, y: np.ndarray) -> dict:
    """Fit statistics for a LinearGAM, computed consistently with OLS.

    Returns ``edof``, ``lam``, ``GCV`` (from pygam), plus ``loglik``, ``AIC``
    and ``AICc`` (Gaussian, MLE variance, ``edof + 1`` parameters; see
    :func:`.qap.gaussian_information_criteria`), plus ``r_squared`` and the
    min/max predictions before clipping.
    """
    from .qap import gaussian_information_criteria

    pred = gam.predict(X)
    ic = gaussian_information_criteria(y, pred, gam.statistics_["edof"] + 1)
    return {
        "edof": float(gam.statistics_["edof"]),
        "lam": [float(v) for v in np.ravel(gam.lam)],
        "GCV": float(gam.statistics_["GCV"]),
        "loglik": ic["loglik"],
        "AIC": ic["AIC"],
        "AICc": ic["AICc"],
        "r_squared": gam_r_squared(gam, X, y),
        "pred_min": float(pred.min()),
        "pred_max": float(pred.max()),
    }


def select_gam_splines(geo_dist, jaccard, candidates=DEFAULT_SPLINE_CANDIDATES, active=None):
    """Fit a distance GAM for each candidate basis size and pick the minimum GCV.

    Returns
    -------
    best : int
        Basis size with the lowest GCV score.
    table : DataFrame
        One row per candidate: ``n_splines``, ``edof``, ``lam``, ``GCV``,
        ``AIC``, ``AICc``, ``r_squared``.
    """
    i, j = pair_index(geo_dist.shape[0], active)
    X = geo_dist[i, j].reshape(-1, 1)
    y = jaccard[i, j]
    rows = []
    for k in candidates:
        gam = fit_distance_gam(geo_dist, jaccard, n_splines=k, active=active)
        st = gam_fit_stats(gam, X, y)
        rows.append({"n_splines": k, "edof": st["edof"], "lam": st["lam"][0], "GCV": st["GCV"],
                     "AIC": st["AIC"], "AICc": st["AICc"], "r_squared": st["r_squared"]})
    table = pd.DataFrame(rows)
    best = int(table.loc[table["GCV"].idxmin(), "n_splines"])
    return best, table


def similarity_matrix(state: ModelState, model: str = "gam") -> np.ndarray:
    """Predicted similarity between every pair of units (diagonal = 1).

    Row *q* gives the similarity of query unit *q* to every unit.
    """
    n = len(state.country_names)
    if model == "gam":
        sims = state.gam_model.predict(state.geo_dist_matrix.reshape(-1, 1)).reshape(n, n)
    elif model == "gam_network":
        if state.network_gam_model is None:
            raise ValueError("State has no network GAM; fit one with fit_network_gam().")
        X = network_features(state.geo_dist_matrix, state.network_dist_matrix).reshape(-1, 3)
        sims = state.network_gam_model.predict(X).reshape(n, n)
    elif model == "adjacency":
        sims = state.adj_matrix.astype(float)
    elif model == "network":
        d = state.network_dist_matrix
        sims = np.where(np.isfinite(d), 1.0 / (1.0 + np.where(np.isfinite(d), d, 0.0)), 0.0)
    elif model == "observed":
        sims = state.jaccard_matrix.astype(float).copy()
    else:
        raise ValueError(f"Unknown model {model!r}; expected one of {SIMILARITY_MODELS}")
    sims = np.clip(sims, 0.0, 1.0)
    np.fill_diagonal(sims, 1.0)
    return sims


def predict_similarity(country_idx: int, state: ModelState, model: str = "gam") -> np.ndarray:
    """Predicted similarity between one query unit and every unit (self = 1)."""
    return similarity_matrix(state, model)[country_idx]
