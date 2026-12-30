import numpy as np
import pytest

from spatial_network_prior.validation import (
    ScoreMethod,
    cross_validate,
    fit_shape,
    heldout_log_scores,
    make_folds,
    summarize,
)

METHODS = (
    ScoreMethod("adjacency_max", "adjacency", "max"),
    ScoreMethod("network_max", "network", "max"),
    ScoreMethod("observed_max", "observed", "max"),
    ScoreMethod("uniform", "uniform", "max"),
)


@pytest.fixture(scope="module")
def toy():
    """Two regions of four units; species are shared within a region."""
    rng = np.random.default_rng(0)
    n_units, n_species = 8, 120
    region = np.repeat([0, 1], 4)
    home = rng.integers(0, 2, n_species)
    P = (region[None, :] == home[:, None]) & (rng.random((n_species, n_units)) < 0.6)
    P[P.sum(axis=1) == 0, 0] = True
    adj = np.zeros((n_units, n_units), int)
    for i in range(n_units - 1):
        if region[i] == region[i + 1]:
            adj[i, i + 1] = adj[i + 1, i] = 1
    net = np.where(region[:, None] == region[None, :], np.abs(np.subtract.outer(range(8), range(8))), np.inf)
    geo = np.abs(np.subtract.outer(np.arange(8.0), np.arange(8.0))) * 500
    return P, geo, net.astype(float), adj


def test_folds_partition_records(toy):
    P = toy[0]
    records, fold = make_folds(P, 5, seed=1)
    assert len(records) == P.sum() and set(fold) == set(range(5))


def test_cross_validation_metrics(toy):
    P, geo, net, adj = toy
    cv = cross_validate(P, geo, net, adj, n_splines=5, n_folds=4, seed=2, methods=METHODS)
    fits = {m.name: fit_shape(cv, m.name) for m in METHODS}
    table = summarize(cv, fits).set_index("method")
    # Uniform: AUC exactly 0.5 and log score exactly -log(n_unlisted)
    assert table.loc["uniform", "auc"] == pytest.approx(0.5)
    rec = cv.records["uniform"]
    ll = heldout_log_scores(cv, "uniform", fits["uniform"]["lam"], fits["uniform"]["gamma"])
    assert np.allclose(ll, -np.log(rec["n_unlisted"].to_numpy()))
    # Region-structured data: geography beats uniform
    assert table.loc["observed_max", "auc"] > 0.7
    assert table.loc["observed_max", "gain_vs_uniform"] > 0
    assert 0 <= table["recall@10"].min() and table["recall@10"].max() <= 1
