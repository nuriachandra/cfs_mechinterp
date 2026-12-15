"""Tests of the Shapley aggregation step (Def. 3.2, Eq. 7; Cor. A.18), independent of any SCM."""
import itertools
import math

import numpy as np
import pytest

from methods.cf_shapley.shapley import (marginal_moments, sample_coalitions, sample_permutations,
                                        shapley_by_permutations, shapley_values, shapley_weight, shapley_weight_matrix)


def as_fn(v, n):
    return lambda s: v[sum(1 << i for i in s)]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_weight_matrix_equals_eq7_over_all_orderings(n):
    """phi = v @ W must equal Eq. 7 read literally: the mean over all n! orderings of v(pi_<=X) - v(pi_<X)."""
    rng = np.random.default_rng(n)
    v = rng.normal(size=2 ** n)
    literal = shapley_by_permutations(as_fn(v, n), list(range(n)))
    np.testing.assert_allclose(shapley_values(v), [literal[i] for i in range(n)], atol=1e-12)


def test_weights_sum_to_one_per_player():
    """The weights w(|S|) over S not containing i are a probability distribution over pi_<i (App. B.3)."""
    n = 6
    W = shapley_weight_matrix(n)
    for i in range(n):
        assert math.isclose(W[[m for m in range(2 ** n) if m >> i & 1], i].sum(), 1.0)


def test_efficiency_row_sums():
    """Cor. A.18 (efficiency): sum_X phi_X = v(X) - v(empty), for every v."""
    n = 5
    W = shapley_weight_matrix(n)
    expected = np.zeros(2 ** n)
    expected[0], expected[-1] = -1.0, 1.0
    np.testing.assert_allclose(W.sum(1), expected, atol=1e-12)


def test_null_player_and_symmetry():
    """Cor. A.18 (null player, symmetry) on a game where player 2 never matters and 0, 1 are interchangeable."""
    v = np.zeros(8)
    for m in range(8):
        a, b = m & 1, m >> 1 & 1
        v[m] = 3 * (a + b) + 5 * a * b
    phi = shapley_values(v)
    assert phi[2] == pytest.approx(0)
    assert phi[0] == pytest.approx(phi[1])


def test_marginality():
    """Cor. A.18 (marginality): adding a constant to v (which leaves all marginals unchanged) leaves phi unchanged."""
    v = np.random.default_rng(0).normal(size=16)
    np.testing.assert_allclose(shapley_values(v), shapley_values(v + 7.0))


def test_marginal_moments():
    """First moment of Delta is phi; second moment matches Eq. 7's integrand squared, averaged over orderings."""
    n = 4
    v = np.random.default_rng(1).normal(size=2 ** n)
    m1, m2 = marginal_moments(v)
    np.testing.assert_allclose(m1, shapley_values(v))
    total = np.zeros(n)
    perms = list(itertools.permutations(range(n)))
    for pi in perms:
        m = 0
        for p in pi:
            total[p] += (v[m | 1 << p] - v[m]) ** 2
            m |= 1 << p
    np.testing.assert_allclose(m2, total / len(perms))


def test_sampled_permutations_converge():
    """The Monte Carlo form of Eq. 7 (sampled orderings, App. C.3.2) is unbiased and keeps efficiency per draw."""
    n = 6
    rng = np.random.default_rng(2)
    v = rng.normal(size=2 ** n)
    perms = sample_permutations(list(range(n)), 4000, rng)
    est = shapley_by_permutations(as_fn(v, n), list(range(n)), perms)
    exact = shapley_values(v)
    assert sum(est.values()) == pytest.approx(v[-1] - v[0])
    np.testing.assert_allclose([est[i] for i in range(n)], exact, atol=0.1)


# ---- Monte Carlo by sampling coalitions (Owen's multilinear form) ---------------------------------------

def sampled_shapley(value_fn, n: int, m: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Marginals Delta_i(S) = v(S ∪ {i}) - v(S) for m sampled coalitions per player, on a known game.

    value_fn maps a (k, n) bool coalition array to (k,) values. Returns delta (m, n): column i holds player
    i's m sampled marginals. Their mean is unbiased for phi_i; the mean of their squares for E[Delta_i^2]."""
    delta = np.zeros((m, n))
    for i in range(n):
        S = sample_coalitions(n, i, m, rng)
        with_i = S.copy()
        with_i[:, i] = True
        delta[:, i] = np.asarray(value_fn(with_i)) - np.asarray(value_fn(S))
    return delta


def vec_fn(v, n):
    """value_fn for sampled_shapley from a value vector indexed by bitmask."""
    return lambda masks: v[masks.astype(np.int64) @ (1 << np.arange(n))]


def test_coalition_distribution_is_shapley_weight():
    """q ~ Unif[0,1], then each other player in S with probability q: P(S) = |S|! (n-|S|-1)! / n!."""
    n, i, m = 4, 1, 200_000
    S = sample_coalitions(n, i, m, np.random.default_rng(0))
    assert not S[:, i].any()
    freq = np.bincount(S.astype(np.int64) @ (1 << np.arange(n)), minlength=2 ** n) / m
    for mask in range(2 ** n):
        if mask >> i & 1:
            assert freq[mask] == 0
        else:
            w = shapley_weight(bin(mask).count("1"), n)
            assert abs(freq[mask] - w) < 4 * np.sqrt(w * (1 - w) / m)


def test_sampled_unbiased():
    """The mean sampled marginal converges to exact Shapley values, within 4 SE, on a random game."""
    n, m = 5, 20_000
    v = np.random.default_rng(3).normal(size=2 ** n)
    delta = sampled_shapley(vec_fn(v, n), n, m, np.random.default_rng(4))
    se = delta.std(0, ddof=1) / np.sqrt(m)
    assert np.abs((delta.mean(0) - shapley_values(v)) / se).max() < 4


def test_sampled_second_moment():
    """The mean squared sampled marginal converges to E[Delta^2] from marginal_moments (Def. A.16)."""
    n = 5
    v = np.random.default_rng(6).normal(size=2 ** n)
    delta = sampled_shapley(vec_fn(v, n), n, 50_000, np.random.default_rng(7))
    np.testing.assert_allclose((delta ** 2).mean(0), marginal_moments(v)[1], rtol=0.05)
