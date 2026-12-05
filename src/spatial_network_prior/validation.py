"""Held-out validation of the non-checklist part of the prior.

Design: the species-unit presence records are split into K folds.  For each
fold the records are hidden and every similarity model (GAMs included) is
refit on the remaining records.  Each hidden record (s, c) is then a species
that is truly present in *c* but missing from *c*'s training checklist.  This
is the situation the non-checklist component ``v_c`` exists for: an
incomplete survey or a range expansion.  Metrics per hidden record:

* ``log v_c(s)``: the held-out log score, which is used to estimate
  ``lam`` and ``gamma``.  It is compared with a uniform guess over the
  non-checklist species, ``-log(n_unlisted)``.
* AUC: the probability that the hidden species outscores a species that is
  truly absent from *c*.  Ties count 0.5.
* recall@k: the probability that the hidden species ranks in the top *k*
  non-checklist species, with ties broken at random.

The checklist weight ``epsilon`` is not estimated here.  Every held-out
record is off-checklist by construction, so these data cannot identify how
often real specimens fall off the checklist.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prediction import DEFAULT_MIN_WEIGHT, occurrence_scores
from .similarity import fit_distance_gam, fit_network_gam, jaccard_similarity_matrix, network_features


@dataclass(frozen=True)
class ScoreMethod:
    """A similarity model combined with an aggregation rule."""

    name: str
    similarity: str  # gam | gam_network | observed | adjacency | network | uniform
    aggregation: str = "max"
    label: str = ""


DEFAULT_METHODS: tuple[ScoreMethod, ...] = (
    ScoreMethod("gam_max", "gam", "max", "GAM (distance), ARGMAX"),
    ScoreMethod("gam_wsum", "gam", "wsum", "GAM (distance), weighted sum"),
    ScoreMethod("gamnet_max", "gam_network", "max", "GAM (distance + border network), ARGMAX"),
    ScoreMethod("gamnet_wsum", "gam_network", "wsum", "GAM (distance + border network), weighted sum"),
    ScoreMethod("observed_max", "observed", "max", "Observed Jaccard, ARGMAX"),
    ScoreMethod("adjacency_max", "adjacency", "max", "Shared border, ARGMAX"),
    ScoreMethod("network_max", "network", "max", "Border-crossing distance, ARGMAX"),
    ScoreMethod("uniform", "uniform", "max", "Uniform (no geography)"),
)

#: Candidates for the production prior, from simplest to most complex
#: (distance-only before distance + network).  They are spatial models
#: usable for any location.
DEFAULT_PRIOR_CANDIDATES: tuple[str, ...] = ("gam_max", "gam_wsum", "gamnet_max", "gamnet_wsum")

GAMMA_GRID = np.unique(np.concatenate([np.geomspace(0.1, 20.0, 81), [1.0]]))
LAM_GRID = np.logspace(-8.0, 1.0, 91)
RECALL_K = (10, 50, 100)


@dataclass
class CrossValidationResult:
    """Per-record held-out scores plus the sufficient statistics for fitting."""

    records: dict[str, pd.DataFrame]   # method -> one row per held-out record
    power_sums: dict[str, np.ndarray]  # method -> (n_groups, n_gamma) sum of score**gamma
    n_unlisted: np.ndarray             # (n_groups,) non-checklist species per (fold, unit)
    gamma_grid: np.ndarray
    methods: tuple[ScoreMethod, ...]
    n_folds: int
    seed: int
    n_splines: int


def make_folds(presence: np.ndarray, n_folds: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Assign every presence record (species_idx, unit_idx) to a fold."""
    records = np.argwhere(np.asarray(presence, dtype=bool))
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(records)) % n_folds
    return records, fold


def _fold_similarities(methods, P, geo_dist, network_dist, adj, n_splines, active) -> dict[str, np.ndarray]:
    n = geo_dist.shape[0]
    needed = {m.similarity for m in methods}
    J = jaccard_similarity_matrix(P)
    sims: dict[str, np.ndarray] = {}
    if "gam" in needed:
        gam = fit_distance_gam(geo_dist, J, n_splines=n_splines, active=active)
        sims["gam"] = gam.predict(geo_dist.reshape(-1, 1)).reshape(n, n)
    if "gam_network" in needed:
        ngam = fit_network_gam(geo_dist, network_dist, J, n_splines=n_splines, active=active)
        sims["gam_network"] = ngam.predict(network_features(geo_dist, network_dist).reshape(-1, 3)).reshape(n, n)
    if "observed" in needed:
        sims["observed"] = J.copy()
    if "adjacency" in needed:
        sims["adjacency"] = adj.astype(float)
    if "network" in needed:
        finite = np.isfinite(network_dist)
        sims["network"] = np.where(finite, 1.0 / (1.0 + np.where(finite, network_dist, 0.0)), 0.0)
    for key in sims:
        sims[key] = np.clip(sims[key], 0.0, 1.0)
        np.fill_diagonal(sims[key], 1.0)
    return sims


def cross_validate(
    presence: np.ndarray,
    geo_dist: np.ndarray,
    network_dist: np.ndarray,
    adj: np.ndarray,
    *,
    n_splines: int,
    n_folds: int = 10,
    seed: int = 20261205,
    methods: tuple[ScoreMethod, ...] = DEFAULT_METHODS,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    gamma_grid: np.ndarray = GAMMA_GRID,
) -> CrossValidationResult:
    """K-fold held-out evaluation of every score method.

    Parameters
    ----------
    presence : (n_species, n_units) bool array
    geo_dist, network_dist, adj : (n_units, n_units) arrays
    n_splines : int
        Basis size of the distance smooth (refit, with GCV-chosen smoothing,
        within every fold).
    """
    presence = np.asarray(presence, dtype=bool)
    n_units_per_species = presence.sum(axis=1)
    records, fold = make_folds(presence, n_folds, seed)
    gamma_grid = np.asarray(gamma_grid, dtype=float)

    rows: dict[str, list[dict]] = {m.name: [] for m in methods}
    power: dict[str, list[np.ndarray]] = {m.name: [] for m in methods}
    n_unlisted: list[int] = []
    group = 0

    for k in range(n_folds):
        test = records[fold == k]
        P = presence.copy()
        P[test[:, 0], test[:, 1]] = False
        active = P.any(axis=0)
        sims = _fold_similarities(methods, P, geo_dist, network_dist, adj, n_splines, active)

        for c in np.unique(test[:, 1]):
            held = test[test[:, 1] == c, 0]
            unlisted = ~P[:, c]
            absent = ~presence[:, c]
            n_u = int(unlisted.sum())
            n_unlisted.append(n_u)
            for m in methods:
                if m.similarity == "uniform":
                    score = np.zeros(presence.shape[0])
                else:
                    score, _ = occurrence_scores(
                        P, sims[m.similarity][c], aggregation=m.aggregation, query_idx=int(c),
                        min_weight=min_weight,
                    )
                s_unl = np.sort(score[unlisted])
                power[m.name].append(np.power(s_unl[None, :], gamma_grid[:, None]).sum(axis=1))
                s_held = score[held]
                s_abs = np.sort(score[absent])
                lo = np.searchsorted(s_abs, s_held, "left")
                hi = np.searchsorted(s_abs, s_held, "right")
                g_lo = np.searchsorted(s_unl, s_held, "left")
                g_hi = np.searchsorted(s_unl, s_held, "right")
                rows[m.name].append(pd.DataFrame({
                    "fold": k,
                    "unit_idx": int(c),
                    "species_idx": held,
                    "score": s_held,
                    "auc": (lo + 0.5 * (hi - lo)) / len(s_abs),
                    "n_greater": n_u - g_hi,
                    "n_equal": g_hi - g_lo,
                    "n_unlisted": n_u,
                    "species_n_units": n_units_per_species[held],
                    "group": group,
                }))
            group += 1

    return CrossValidationResult(
        records={name: pd.concat(parts, ignore_index=True) for name, parts in rows.items()},
        power_sums={name: np.vstack(parts) for name, parts in power.items()},
        n_unlisted=np.asarray(n_unlisted, dtype=float),
        gamma_grid=gamma_grid,
        methods=tuple(methods),
        n_folds=n_folds,
        seed=seed,
        n_splines=n_splines,
    )


def _gamma_index(cv: CrossValidationResult, gamma: float) -> int:
    idx = int(np.argmin(np.abs(cv.gamma_grid - gamma)))
    if not np.isclose(cv.gamma_grid[idx], gamma):
        raise ValueError(f"gamma={gamma} is not on the validation grid")
    return idx


def heldout_log_scores(cv: CrossValidationResult, method: str, lam: float, gamma: float,
                       mask: np.ndarray | None = None) -> np.ndarray:
    """Per-record ``log v_c(s)`` for one method at (*lam*, *gamma*)."""
    rec = cv.records[method]
    gi = _gamma_index(cv, gamma)
    g = rec["group"].to_numpy()
    num = lam + np.power(rec["score"].to_numpy(), gamma)
    den = lam * cv.n_unlisted[g] + cv.power_sums[method][g, gi]
    out = np.log(num) - np.log(den)
    return out if mask is None else out[mask]


def fit_shape(cv: CrossValidationResult, method: str, lam_grid: np.ndarray = LAM_GRID) -> dict:
    """Grid-search (*lam*, *gamma*) maximising the mean held-out log score."""
    rec = cv.records[method]
    g = rec["group"].to_numpy()
    score = rec["score"].to_numpy()
    n_u = cv.n_unlisted[g]
    lam_grid = np.asarray(lam_grid, dtype=float)[:, None]
    best = (-np.inf, None, None)
    for gi, gamma in enumerate(cv.gamma_grid):
        num = np.power(score, gamma)[None, :]
        T = cv.power_sums[method][g, gi][None, :]
        mean_ll = (np.log(lam_grid + num) - np.log(lam_grid * n_u[None, :] + T)).mean(axis=1)
        j = int(np.argmax(mean_ll))
        if mean_ll[j] > best[0]:
            best = (float(mean_ll[j]), float(lam_grid[j, 0]), float(gamma))
    return {"method": method, "mean_log_score": best[0], "lam": best[1], "gamma": best[2]}


def _recall_at(rec: pd.DataFrame, k: int) -> np.ndarray:
    return np.clip((k - rec["n_greater"].to_numpy()) / rec["n_equal"].to_numpy(), 0.0, 1.0)


def summarize(cv: CrossValidationResult, fits: dict[str, dict], *, min_species_units: int = 1) -> pd.DataFrame:
    """Table of held-out metrics per method.

    *min_species_units* restricts to records of species recorded in at least
    that many units in the full data.  With ``2``, the species whose only
    record was held out (unpredictable from geography) are left out.
    """
    labels = {m.name: (m.label or m.name) for m in cv.methods}
    rows = []
    for name, fit in fits.items():
        rec = cv.records[name]
        mask = rec["species_n_units"].to_numpy() >= min_species_units
        sub = rec[mask]
        ll = heldout_log_scores(cv, name, fit["lam"], fit["gamma"], mask)
        uniform_ll = -np.log(sub["n_unlisted"].to_numpy(dtype=float))
        row = {
            "method": name,
            "label": labels.get(name, name),
            "lam": fit["lam"],
            "gamma": fit["gamma"],
            "n_records": int(mask.sum()),
            "mean_log_score": float(ll.mean()),
            "gain_vs_uniform": float((ll - uniform_ll).mean()),
            "auc": float(sub["auc"].mean()),
        }
        row["likelihood_ratio"] = float(np.exp(row["gain_vs_uniform"]))
        for k in RECALL_K:
            row[f"recall@{k}"] = float(_recall_at(sub, k).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_log_score", ascending=False, kind="stable").reset_index(drop=True)


def fold_log_scores(cv: CrossValidationResult, fits: dict[str, dict]) -> pd.DataFrame:
    """Mean held-out log score per fold (rows) and method (columns)."""
    out = {}
    for name, fit in fits.items():
        ll = heldout_log_scores(cv, name, fit["lam"], fit["gamma"])
        out[name] = pd.Series(ll).groupby(cv.records[name]["fold"].to_numpy()).mean()
    return pd.DataFrame(out)


def select_one_se(cv: CrossValidationResult, fits: dict[str, dict], candidates: list[str]) -> dict:
    """One-standard-error rule (Hastie, Tibshirani & Friedman 2009, §7.10).

    *candidates* are listed from simplest to most complex.  The function
    returns the first candidate whose cross-validated mean log score is within
    one standard error of the best candidate's.  That standard error is the
    standard deviation of the best candidate's per-fold means divided by
    sqrt(K).
    """
    pf = fold_log_scores(cv, {c: fits[c] for c in candidates})
    means = pf.mean()
    best = means.idxmax()
    se = float(pf[best].std(ddof=1) / np.sqrt(len(pf)))
    chosen = next(c for c in candidates if means[c] >= means[best] - se)
    return {"chosen": chosen, "best": best, "se_best": se, "means": means.to_dict(),
            "per_fold": pf}


def validation_metadata(cv: CrossValidationResult, summary: pd.DataFrame, chosen: str) -> dict:
    """Compact JSON-serialisable summary (stored in the cache index)."""
    row = summary.set_index("method").loc[chosen]
    return {
        "design": f"{cv.n_folds}-fold held-out presence records (seed {cv.seed})",
        "n_heldout_records": int(row["n_records"]),
        "mean_log_score": float(row["mean_log_score"]),
        "gain_vs_uniform": float(row["gain_vs_uniform"]),
        "auc": float(row["auc"]),
        **{f"recall_at_{k}": float(row[f"recall@{k}"]) for k in RECALL_K},
    }
