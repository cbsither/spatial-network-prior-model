import numpy as np
import pytest

from spatial_network_prior.prediction import (
    legacy_argmax_alpha,
    mixture_prior,
    nonchecklist_weights,
    occurrence_scores,
)
from spatial_network_prior.similarity import jaccard_similarity_matrix

rng = np.random.default_rng(1)


def test_jaccard_matches_set_definition():
    P = rng.random((40, 6)) < 0.3
    J = jaccard_similarity_matrix(P)
    for a in range(6):
        for b in range(6):
            A, B = set(np.flatnonzero(P[:, a])), set(np.flatnonzero(P[:, b]))
            expected = len(A & B) / len(A | B) if A | B else 0.0
            assert J[a, b] == expected


def test_max_scores_match_explicit_loop():
    P = rng.random((50, 7)) < 0.25
    sims = rng.random(7)
    score, source = occurrence_scores(P, sims, aggregation="max")
    for s in range(50):
        present = np.flatnonzero(P[s])
        if present.size:
            assert score[s] == sims[present].max()
            assert source[s] == present[np.argmax(sims[present])]
        else:
            assert score[s] == 0 and source[s] == -1


def test_weighted_sum_excludes_query_and_normalises():
    P = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]], dtype=bool)
    sims = np.array([1.0, 0.5, 0.25])
    score, source = occurrence_scores(P, sims, aggregation="wsum", query_idx=0)
    w = np.array([0.0, 0.5, 0.25]) / 0.75
    assert np.allclose(score, P.astype(float) @ w)
    assert source.tolist() == [0, 1, 0]  # most similar unit where each species occurs


def test_mixture_prior_structure():
    listed = np.array([True, True, False, False, False])
    score = np.array([1.0, 1.0, 0.8, 0.2, 0.0])
    out = mixture_prior(listed, score, lam=0.01, gamma=2.0, epsilon=0.1, concentration=10)
    p = out["probabilities"]
    assert p.sum() == pytest.approx(1.0)
    assert p[listed].sum() == pytest.approx(0.9)
    assert p[0] == p[1]
    assert p[2] > p[3] > p[4] > 0
    assert np.allclose(out["alpha"], 10 * p)


def test_empty_checklist_puts_all_mass_off_list():
    out = mixture_prior(np.zeros(3, bool), np.array([0.5, 0.1, 0.0]), lam=0.1, gamma=1.0, epsilon=0.05)
    assert out["epsilon"] == 1.0 and out["probabilities"].sum() == pytest.approx(1.0)


def test_parameters_are_validated():
    with pytest.raises(ValueError):
        nonchecklist_weights(np.array([0.5]), lam=0.0, gamma=1.0)
    with pytest.raises(ValueError):
        mixture_prior(np.array([True, False]), np.array([1.0, 0.1]), lam=0.1, gamma=1.0, epsilon=1.5)


def test_legacy_formulation_is_capped_at_two_to_one():
    alpha = legacy_argmax_alpha(np.array([1.0, 0.3, 0.0]))
    assert alpha.max() / alpha.min() == 2.0
