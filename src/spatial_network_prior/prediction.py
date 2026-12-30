"""Geographic species priors.

For a query unit *c* the prior over all species is a two-part mixture::

    p_c(s) = (1 - epsilon) * u_c(s) + epsilon * v_c(s)

``u_c``
    Uniform over the species recorded in *c* (its checklist).
``v_c``
    Distribution over the species *not* recorded in *c*::

        v_c(s) ∝ lam + score_c(s) ** gamma

    ``score_c(s)`` in [0, 1] measures how close the species' known range is to
    *c*.  ``"max"`` (ARGMAX) takes the highest predicted similarity between *c*
    and any unit where the species is recorded; ``"wsum"`` averages presence
    over units weighted by similarity.  ``lam`` > 0 keeps every species
    possible.  ``gamma`` sets how quickly probability falls with distance.
    Both are estimated from held-out records (:mod:`.validation`).
``epsilon``
    Prior probability that a specimen belongs to a species not on the
    checklist.  Presence-only data cannot identify it, so it is an explicit,
    user-adjustable assumption.

The Dirichlet parameters are ``alpha = concentration * p``, so the Dirichlet
mean is ``p``.  The default concentration equals the number of species, which
is the total concentration of the uniform Dirichlet(1, ..., 1).

The original formulation was ``alpha = 1 + score``, with score = 1 for recorded
species.  It confined alpha to [1, 2], so no species was ever more than twice
as probable as any other.  In the shipped v1 cache, 77% to 99.9% of each
country's prior mass fell on species never recorded there.
:func:`legacy_argmax_alpha` keeps it for comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .similarity import ModelState, similarity_matrix

AGGREGATIONS = ("max", "wsum")
DEFAULT_EPSILON = 0.05
DEFAULT_MIN_WEIGHT = 0.01


def occurrence_scores(
    presence: np.ndarray,
    sims: np.ndarray,
    *,
    aggregation: str = "max",
    query_idx: int | None = None,
    min_weight: float = DEFAULT_MIN_WEIGHT,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Score every species by how close its known range is to the query.

    Parameters
    ----------
    presence : (n_species, n_units) bool array
    sims : (n_units,) array
        Similarity of the query unit to each unit, in [0, 1].
    aggregation : ``"max"`` or ``"wsum"``
        ``"max"``: highest similarity among units where the species occurs
        (0 if it occurs nowhere).  ``"wsum"``: similarity-weighted share of
        units where it occurs.  Weights below *min_weight*, the query unit, and
        units without records are excluded; the remaining weights sum to 1.
    query_idx : int, optional
        Column of the query unit (required for ``"wsum"``).

    Returns
    -------
    score : (n_species,) array in [0, 1]
    source_idx : (n_species,) int array
        Unit with the highest similarity among those where the species is
        recorded (-1 if it is recorded nowhere).  Under ``"max"`` this unit
        supplies the score.  Under ``"wsum"`` it is the largest single
        contributor, reported to explain the prediction.
    """
    presence = np.asarray(presence, dtype=bool)
    sims = np.asarray(sims, dtype=float)
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation {aggregation!r}; expected one of {AGGREGATIONS}")
    weighted = np.where(presence, sims[None, :], -1.0)
    source = weighted.argmax(axis=1)
    best = weighted[np.arange(presence.shape[0]), source]
    none = best < 0
    source[none] = -1
    if aggregation == "max":
        best[none] = 0.0
        return best, source
    if query_idx is None:
        raise ValueError("query_idx is required for aggregation='wsum'")
    w = np.where(sims >= min_weight, sims, 0.0)
    w[query_idx] = 0.0
    w[~presence.any(axis=0)] = 0.0
    total = w.sum()
    if total <= 0:
        return np.zeros(presence.shape[0]), source
    return presence.astype(float) @ (w / total), source


def nonchecklist_weights(score: np.ndarray, lam: float, gamma: float) -> np.ndarray:
    """Unnormalised ``lam + score ** gamma``."""
    if lam <= 0:
        raise ValueError("lam must be > 0 so that every species keeps nonzero probability")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    return lam + np.power(np.clip(score, 0.0, 1.0), gamma)


def mixture_prior(
    in_checklist: np.ndarray,
    score: np.ndarray,
    *,
    lam: float,
    gamma: float,
    epsilon: float = DEFAULT_EPSILON,
    concentration: float | None = None,
) -> dict:
    """Combine checklist and non-checklist components into one prior.

    Returns a dict with ``probabilities``, ``alpha``, ``v`` (non-checklist
    distribution, zero on checklist species), ``epsilon`` (the value used:
    1.0 when the checklist is empty) and ``concentration``.
    """
    in_checklist = np.asarray(in_checklist, dtype=bool)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must lie in [0, 1]")
    n_species = in_checklist.size
    n_listed = int(in_checklist.sum())
    eps = 1.0 if n_listed == 0 else float(epsilon)
    if n_listed == n_species:
        eps = 0.0

    v = np.zeros(n_species)
    off = ~in_checklist
    if off.any():
        w = nonchecklist_weights(np.asarray(score, dtype=float)[off], lam, gamma)
        v[off] = w / w.sum()
    p = eps * v
    if n_listed:
        p[in_checklist] += (1.0 - eps) / n_listed
    conc = float(n_species if concentration is None else concentration)
    return {"probabilities": p, "alpha": conc * p, "v": v, "epsilon": eps, "concentration": conc}


def legacy_argmax_alpha(score_with_self: np.ndarray, alpha_prior: float = 1.0) -> np.ndarray:
    """The original formulation, ``alpha = alpha_prior + max_similarity``.

    Kept only for comparison; *score_with_self* is 1 for recorded species.
    """
    return alpha_prior + np.asarray(score_with_self, dtype=float)


def predict_species_distribution(
    country: str,
    state: ModelState,
    *,
    lam: float,
    gamma: float,
    model: str = "gam",
    aggregation: str = "max",
    epsilon: float = DEFAULT_EPSILON,
    concentration: float | None = None,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    sims: np.ndarray | None = None,
) -> dict:
    """Geographic prior over all species for one query unit.

    Parameters
    ----------
    country : str
        Query unit; must be in ``state.country_names``.
    state : ModelState
    lam, gamma : float
        Shape of the non-checklist component, usually from
        :func:`.validation.fit_shape`.
    model : str
        Similarity model (see :data:`.similarity.SIMILARITY_MODELS`).
    aggregation : ``"max"`` or ``"wsum"``
    epsilon, concentration : float
        See the module docstring.
    sims : array, optional
        Precomputed :func:`.similarity.similarity_matrix` for *model*.

    Returns
    -------
    dict
        ``alpha``, ``probabilities``, ``species``, ``in_query_country``,
        ``score``, ``source_country``, ``v``, ``epsilon``, ``concentration``,
        ``lam``, ``gamma``, ``model``, ``aggregation``, ``query_country``.
    """
    if country not in state.country_names:
        raise ValueError(f"Country '{country}' not found in dataset")
    q = state.country_names.index(country)
    if sims is None:
        sims = similarity_matrix(state, model)
    presence = state.presence
    in_list = presence[:, q]
    score, source = occurrence_scores(
        presence, sims[q], aggregation=aggregation, query_idx=q, min_weight=min_weight
    )
    prior = mixture_prior(in_list, score, lam=lam, gamma=gamma, epsilon=epsilon,
                          concentration=concentration)
    names = np.asarray(state.country_names, dtype=object)
    source_country = np.where(source >= 0, names[np.clip(source, 0, None)], None)
    return {
        "alpha": prior["alpha"],
        "probabilities": prior["probabilities"],
        "species": list(state.species_df.index),
        "in_query_country": in_list,
        "score": score,
        "source_country": source_country,
        "v": prior["v"],
        "epsilon": prior["epsilon"],
        "concentration": prior["concentration"],
        "lam": lam,
        "gamma": gamma,
        "model": model,
        "aggregation": aggregation,
        "query_country": country,
    }


def get_top_species(prediction: dict, n: int = 20, min_prob: float = 0.0) -> pd.DataFrame:
    """The *n* most probable species from :func:`predict_species_distribution`."""
    df = pd.DataFrame(
        {
            "Species": prediction["species"],
            "Probability": prediction["probabilities"],
            "Alpha": prediction["alpha"],
            "Score": prediction["score"],
            "Source_Country": prediction["source_country"],
            "In_Query_Country": prediction["in_query_country"],
        }
    )
    df = df[df["Probability"] >= min_prob]
    return df.sort_values("Probability", ascending=False, kind="stable").head(n)
