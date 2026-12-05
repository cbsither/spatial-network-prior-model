"""Quadratic Assignment Procedure (QAP) tests for country-pair (dyadic) data.

Each unit appears in many pairs, so pairs are not independent observations.
QAP builds null distributions by relabelling units: the rows and columns of a
matrix are permuted together, which preserves the dependence structure.

* :func:`qap_correlation` / :func:`qap_regression`: one predictor matrix.
* :func:`two_part_qap`: network distance, which is infinite between
  disconnected units.  Part 1 tests connectivity.  Part 2 tests distance among
  connected pairs, permuting labels only within connected components so the
  set of connected pairs is unchanged.
* :func:`mrqap_dsp`: multiple-regression QAP with Dekker, Krackhardt &
  Snijders' (2007) double semi-partialling, robust to collinear predictors.
* :func:`freedman_lane_qap`: joint test of a block of predictors.  It permutes
  the residual matrix of the reduced model (Freedman & Lane 1983, in QAP form).

All p-values are ``(b + 1) / (n_perms + 1)``, where *b* counts permutation
statistics at least as extreme as the observed one, so a p-value is never 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def upper_tri(matrix: np.ndarray) -> np.ndarray:
    """Upper-triangle (k=1) entries as a vector."""
    i, j = np.triu_indices(matrix.shape[0], k=1)
    return np.asarray(matrix)[i, j]


def symmetric_from_upper(vec: np.ndarray, n: int) -> np.ndarray:
    """Symmetric matrix with zero diagonal from an upper-triangle vector."""
    out = np.zeros((n, n))
    i, j = np.triu_indices(n, k=1)
    out[i, j] = vec
    out[j, i] = vec
    return out


def permutation_p_value(null: np.ndarray, observed: float, two_sided: bool = True) -> float:
    """``(b + 1) / (n + 1)`` permutation p-value."""
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    b = np.sum(np.abs(null) >= abs(observed)) if two_sided else np.sum(null >= observed)
    return float((b + 1) / (null.size + 1))


def _permuted_upper(matrix: np.ndarray, perm: np.ndarray, iu: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return matrix[perm[iu[0]], perm[iu[1]]]


def gaussian_information_criteria(y: np.ndarray, yhat: np.ndarray, n_params: float) -> dict:
    """Gaussian log-likelihood at the MLE variance, with AIC and AICc.

    *n_params* counts the mean parameters (effective degrees of freedom for a
    GAM) plus one for the variance.  This is computed directly because
    pygam 0.11.0 reports invalid Gaussian log-likelihoods: it stores the
    variance in ``scale`` but passes it to ``scipy.stats.norm`` as a standard
    deviation.  Pairs are treated as independent, so use these values for
    description only; QAP supplies the inference.
    """
    y = np.asarray(y, dtype=float)
    resid = y - np.asarray(yhat, dtype=float)
    n = y.size
    rss = float(resid @ resid)
    sigma2 = max(rss / n, 1e-12)
    loglik = -0.5 * n * (np.log(2 * np.pi) + 1 + np.log(sigma2))
    aic = 2 * n_params - 2 * loglik
    return {
        "n": n, "rss": rss, "sigma2_mle": sigma2, "loglik": float(loglik), "n_params": float(n_params),
        "AIC": float(aic), "AICc": float(aic + 2 * n_params * (n_params + 1) / max(n - n_params - 1, 1)),
    }


def ols_gaussian_fit_stats(x: np.ndarray, y: np.ndarray) -> dict:
    """Simple OLS ``y = b0 + b1 x`` with a Gaussian log-likelihood and AIC.

    The log-likelihood treats pairs as independent, so AIC comparisons on
    dyadic data overstate the evidence.  Use the QAP p-values for inference.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = x.size
    sxx = np.sum((x - x.mean()) ** 2)
    b1 = np.sum((x - x.mean()) * (y - y.mean())) / sxx
    b0 = y.mean() - b1 * x.mean()
    rss = float(np.sum((y - b0 - b1 * x) ** 2))
    sigma2 = max(rss / n, 1e-12)
    loglik = -0.5 * n * (np.log(2 * np.pi) + 1 + np.log(sigma2))
    k = 3  # b0, b1, sigma^2
    aic = 2 * k - 2 * loglik
    return {
        "n": n, "b0": float(b0), "b1": float(b1), "rss": rss, "sigma2_mle": sigma2,
        "loglik": float(loglik), "df_model": 2, "df_resid": n - 2,
        "AIC": float(aic), "AICc": float(aic + 2 * k * (k + 1) / max(n - k - 1, 1)),
    }


def qap_correlation(x: np.ndarray, y: np.ndarray, n_perms: int = 10_000, seed: int | None = None) -> dict:
    """QAP test of the Pearson correlation between two matrices.

    *x* is relabelled; the multiset of its upper-triangle values is invariant,
    so each permutation only needs a new dot product.
    """
    n = x.shape[0]
    iu = np.triu_indices(n, k=1)
    xv = x[iu].astype(float)
    yv = np.asarray(y, dtype=float)[iu]
    yc = yv - yv.mean()
    x_mean, x_ss = xv.mean(), np.sqrt(np.sum((xv - xv.mean()) ** 2))
    denom = x_ss * np.sqrt(np.sum(yc**2))
    observed = float(np.dot(xv - x_mean, yc) / denom)
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    null = np.empty(n_perms)
    for b in range(n_perms):
        perm = rng.permutation(n)
        null[b] = np.dot(_permuted_upper(x, perm, iu) - x_mean, yc) / denom
    return {
        "observed_corr": observed,
        "p_value": permutation_p_value(null, observed),
        "null_distribution": null,
        "null_ci_95": (float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))),
        "n_perms": n_perms,
        "seed": seed,
    }


def qap_regression(x: np.ndarray, y: np.ndarray, n_perms: int = 10_000, seed: int | None = None) -> dict:
    """QAP test of the slope of ``y ~ x`` (one predictor matrix)."""
    n = x.shape[0]
    iu = np.triu_indices(n, k=1)
    xv = np.asarray(x, dtype=float)[iu]
    yv = np.asarray(y, dtype=float)[iu]
    fit = ols_gaussian_fit_stats(xv, yv)
    corr = qap_correlation(x, y, n_perms=n_perms, seed=seed)
    scale = np.std(yv) / np.std(xv)  # slope = r * sd(y) / sd(x); sd(x) is permutation-invariant
    null_slopes = corr["null_distribution"] * scale
    return {
        "slope": fit["b1"],
        "intercept": fit["b0"],
        "r_squared": corr["observed_corr"] ** 2,
        "p_value": corr["p_value"],
        "null_slopes": null_slopes,
        "null_ci_95": (float(np.percentile(null_slopes, 2.5)), float(np.percentile(null_slopes, 97.5))),
        "fit_stats": fit,
        "n_perms": n_perms,
        "seed": seed,
    }


def connected_components(network_dist: np.ndarray) -> list[np.ndarray]:
    """Units grouped by connected component (finite network distance)."""
    n = network_dist.shape[0]
    seen = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if not seen[i]:
            members = np.flatnonzero(np.isfinite(network_dist[i]))
            seen[members] = True
            comps.append(members)
    return comps


def two_part_qap(network_dist: np.ndarray, y: np.ndarray, n_perms: int = 10_000, seed: int | None = None) -> dict:
    """Two-part QAP for a network distance matrix with disconnected components.

    Part 1: QAP correlation between the connectivity indicator and *y*.
    Part 2: slope of *y* on network distance among connected pairs.  Its null
    permutes unit labels within connected components only.
    """
    n = network_dist.shape[0]
    iu = np.triu_indices(n, k=1)
    connected = np.isfinite(network_dist).astype(float)
    np.fill_diagonal(connected, 0.0)
    part1 = qap_correlation(connected, y, n_perms=n_perms, seed=seed)
    conn_vec = connected[iu] > 0

    dv = network_dist[iu]
    yv = np.asarray(y, dtype=float)[iu]
    mask = conn_vec
    x_obs, y_obs = dv[mask], yv[mask]
    fit = ols_gaussian_fit_stats(x_obs, y_obs)
    yc = y_obs - y_obs.mean()
    x_mean = x_obs.mean()
    sxx = np.sum((x_obs - x_mean) ** 2)
    comps = [c for c in connected_components(network_dist) if c.size > 1]
    rng = np.random.default_rng(None if seed is None else seed + 1)
    null = np.empty(n_perms)
    for b in range(n_perms):
        perm = np.arange(n)
        for comp in comps:
            perm[comp] = rng.permutation(comp)
        xp = _permuted_upper(network_dist, perm, iu)[mask]
        null[b] = np.dot(xp - x_mean, yc) / sxx  # within-component permutation keeps the multiset of distances
    r2 = 1 - fit["rss"] / np.sum(yc**2)
    return {
        "part1_connectivity": {
            "correlation": part1["observed_corr"],
            "p_value": part1["p_value"],
            "null_distribution": part1["null_distribution"],
            "null_ci_95": part1["null_ci_95"],
            "n_connected": int(conn_vec.sum()),
            "n_disconnected": int((~conn_vec).sum()),
        },
        "part2_distance": {
            "slope": fit["b1"],
            "intercept": fit["b0"],
            "r_squared": float(r2),
            "p_value": permutation_p_value(null, fit["b1"]),
            "null_slopes": null,
            "null_ci_95": (float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))),
            "n_pairs": int(mask.sum()),
            "n_components": len(comps),
        },
        "n_perms": n_perms,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Multiple-regression QAP
# ---------------------------------------------------------------------------
def natural_spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis without intercept (ESL eqs. 5.4-5.5).

    Returns ``len(knots) - 1`` columns: the linear term plus ``K - 2``
    truncated-power terms that are linear beyond the boundary knots.
    """
    x = np.asarray(x, dtype=float)
    k = np.asarray(knots, dtype=float)
    K = k.size

    def d(j):
        return (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[K - 1], 0) ** 3) / (k[K - 1] - k[j])

    cols = [x] + [d(j) - d(K - 2) for j in range(K - 2)]
    return np.stack(cols, axis=-1)


def distance_spline_matrices(geo_dist: np.ndarray, n_knots: int = 10, scale: float = 1000.0) -> dict[str, np.ndarray]:
    """Natural-spline basis of distance as a dict of pair matrices.

    Knots sit at evenly spaced quantiles (2.5% to 97.5%) of the pairwise
    distances.  Distances are divided by *scale* (km -> 1,000 km).
    """
    x = geo_dist / scale
    knots = np.quantile(upper_tri(x), np.linspace(0.025, 0.975, n_knots))
    basis = natural_spline_basis(x, knots)
    return {f"dist_ns{j + 1}": basis[..., j] for j in range(basis.shape[-1])}


def _design(predictors: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    names = list(predictors)
    cols = [np.ones(len(upper_tri(next(iter(predictors.values())))))] + [upper_tri(predictors[k]) for k in names]
    return np.column_stack(cols), ["intercept"] + names


def _qr(Z: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(Z)
    return q


def ols_fit(y: np.ndarray, predictors: dict[str, np.ndarray]) -> dict:
    """OLS of upper-triangle *y* on predictor matrices (classical SEs)."""
    Z, names = _design(predictors)
    yv = upper_tri(y)
    beta, *_ = np.linalg.lstsq(Z, yv, rcond=None)
    resid = yv - Z @ beta
    n, p = Z.shape
    sigma2 = resid @ resid / (n - p)
    se = np.sqrt(np.diag(np.linalg.pinv(Z.T @ Z)) * sigma2)
    tss = np.sum((yv - yv.mean()) ** 2)
    return {
        "coef": pd.Series(beta, index=names),
        "se": pd.Series(se, index=names),
        "r_squared": float(1 - resid @ resid / tss),
        "n_pairs": n,
    }


def mrqap_dsp(
    y: np.ndarray,
    predictors: dict[str, np.ndarray],
    *,
    test: list[str] | None = None,
    n_perms: int = 10_000,
    seed: int | None = None,
) -> dict:
    """Multiple-regression QAP with double semi-partialling (DSP).

    For each tested predictor X_k: regress X_k on the other predictors,
    relabel the residual matrix, and refit.  The permuted t-statistics form
    the null distribution of X_k's t-statistic.  The Frisch-Waugh-Lovell
    identity reduces each refit to vector operations.

    Returns
    -------
    dict
        ``table`` (DataFrame: coef, std_err, t, p_value per predictor; p only
        for tested ones), ``r_squared``, ``n_pairs``, ``nulls`` (per tested
        predictor).
    """
    names = list(predictors)
    test = names if test is None else list(test)
    n = y.shape[0]
    iu = np.triu_indices(n, k=1)
    Z, cols = _design(predictors)
    yv = upper_tri(y)
    N, P = Z.shape
    fit = ols_fit(y, predictors)
    t_obs = fit["coef"] / fit["se"]
    rng = np.random.default_rng(seed)
    p_values, nulls = {}, {}
    for name in test:
        k = cols.index(name)
        others = np.delete(Z, k, axis=1)
        Q = _qr(others)
        xk = Z[:, k]
        e = xk - Q @ (Q.T @ xk)
        E = symmetric_from_upper(e, n)
        y_res = yv - Q @ (Q.T @ yv)
        yy = y_res @ y_res
        null = np.empty(n_perms)
        for b in range(n_perms):
            perm = rng.permutation(n)
            ep = _permuted_upper(E, perm, iu)
            ep = ep - Q @ (Q.T @ ep)
            ee = ep @ ep
            beta = (ep @ y_res) / ee
            rss = yy - beta * beta * ee
            null[b] = beta / np.sqrt(rss / (N - P) / ee)
        p_values[name] = permutation_p_value(null, t_obs[name])
        nulls[name] = null
    table = pd.DataFrame({"coef": fit["coef"], "std_err": fit["se"], "t": t_obs})
    table["p_value"] = pd.Series(p_values)
    return {"table": table, "r_squared": fit["r_squared"], "n_pairs": N, "nulls": nulls,
            "n_perms": n_perms, "seed": seed}


def freedman_lane_qap(
    y: np.ndarray,
    reduced: dict[str, np.ndarray],
    added: dict[str, np.ndarray],
    *,
    n_perms: int = 10_000,
    seed: int | None = None,
) -> dict:
    """Joint QAP test that the *added* predictors improve on the *reduced* model.

    The statistic is the partial F for the added block.  Under the null, the
    reduced model's residual matrix is relabelled and added back to its
    fitted values.

    Returns
    -------
    dict
        ``F``, ``p_value``, ``r2_reduced``, ``r2_full``, ``delta_r2``,
        ``null_F``, ``n_pairs``, ``df_added``.
    """
    n = y.shape[0]
    iu = np.triu_indices(n, k=1)
    Zr, _ = _design(reduced) if reduced else (np.ones((len(iu[0]), 1)), ["intercept"])
    Za, _ = _design(added)
    Zf = np.column_stack([Zr, Za[:, 1:]])
    Qr, Qf = _qr(Zr), _qr(Zf)
    yv = upper_tri(y)
    N, q, pf = len(yv), Zf.shape[1] - Zr.shape[1], Zf.shape[1]
    tss = np.sum((yv - yv.mean()) ** 2)

    def stats(v):
        rss_r = np.sum((v - Qr @ (Qr.T @ v)) ** 2)
        rss_f = np.sum((v - Qf @ (Qf.T @ v)) ** 2)
        return ((rss_r - rss_f) / q) / (rss_f / (N - pf)), rss_r, rss_f

    F_obs, rss_r, rss_f = stats(yv)
    fitted = Qr @ (Qr.T @ yv)
    R = symmetric_from_upper(yv - fitted, n)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perms)
    for b in range(n_perms):
        perm = rng.permutation(n)
        null[b] = stats(fitted + _permuted_upper(R, perm, iu))[0]
    return {
        "F": float(F_obs),
        "p_value": permutation_p_value(null, F_obs, two_sided=False),
        "r2_reduced": float(1 - rss_r / tss),
        "r2_full": float(1 - rss_f / tss),
        "delta_r2": float((rss_r - rss_f) / tss),
        "null_F": null,
        "n_pairs": N,
        "df_added": q,
        "n_perms": n_perms,
        "seed": seed,
    }
