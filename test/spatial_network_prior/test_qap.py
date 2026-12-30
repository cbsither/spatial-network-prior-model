import numpy as np
import pytest

from spatial_network_prior.qap import (
    connected_components,
    freedman_lane_qap,
    mrqap_dsp,
    natural_spline_basis,
    permutation_p_value,
    qap_correlation,
    qap_regression,
    two_part_qap,
    upper_tri,
)


def _sym(m):
    m = np.triu(m, 1)
    return m + m.T


rng = np.random.default_rng(7)
N = 40
X1 = _sym(rng.normal(size=(N, N)))
X2 = _sym(0.7 * X1 + rng.normal(size=(N, N)))  # collinear with X1, no effect on Y
Y = _sym(2.0 * X1 + rng.normal(size=(N, N)))


def test_permutation_p_value_is_never_zero():
    assert permutation_p_value(np.zeros(999), 5.0) == pytest.approx(1 / 1000)


def test_qap_correlation_detects_signal_and_respects_null():
    hit = qap_correlation(X1, Y, n_perms=499, seed=1)
    assert hit["observed_corr"] > 0.5 and hit["p_value"] == pytest.approx(1 / 500)
    noise = _sym(rng.normal(size=(N, N)))
    miss = qap_correlation(noise, Y, n_perms=499, seed=1)
    assert miss["p_value"] > 0.01


def test_qap_regression_slope_matches_ols():
    res = qap_regression(X1, Y, n_perms=99, seed=0)
    slope = np.polyfit(upper_tri(X1), upper_tri(Y), 1)[0]
    assert res["slope"] == pytest.approx(slope)


def test_mrqap_dsp_separates_collinear_predictors():
    res = mrqap_dsp(Y, {"x1": X1, "x2": X2}, n_perms=499, seed=3)
    tab = res["table"]
    assert tab.loc["x1", "p_value"] < 0.01
    assert tab.loc["x2", "p_value"] > 0.05
    assert tab.loc["x1", "coef"] == pytest.approx(2.0, abs=0.1)


def test_freedman_lane_detects_added_block_only_when_it_matters():
    sig = freedman_lane_qap(Y, {"x2": X2}, {"x1": X1}, n_perms=499, seed=4)
    assert sig["p_value"] < 0.01 and sig["delta_r2"] > 0
    null = freedman_lane_qap(Y, {"x1": X1}, {"x2": X2}, n_perms=499, seed=4)
    assert null["p_value"] > 0.05


def test_two_part_qap_reports_components_and_counts():
    d = np.full((6, 6), np.inf)
    for block in ([0, 1, 2], [3, 4, 5]):
        for i in block:
            for j in block:
                d[i, j] = abs(i - j)
    y = _sym(rng.random((6, 6)))
    res = two_part_qap(d, y, n_perms=50, seed=0)
    assert res["part1_connectivity"]["n_connected"] == 6
    assert res["part2_distance"]["n_components"] == 2
    assert len(connected_components(d)) == 2


def test_natural_spline_is_linear_beyond_boundary_knots():
    knots = np.array([1.0, 2.0, 4.0, 7.0])
    x = np.array([8.0, 9.0, 10.0])
    basis = natural_spline_basis(x, knots)
    assert np.allclose(np.diff(basis, n=2, axis=0), 0.0)
