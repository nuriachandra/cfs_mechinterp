"""Shapley aggregation of a coalition value function (Lee, Plecko, Bareinboim, R-135, Def. 3.2 / Eq. 7).

    phi_X = E_{pi ~ Unif(Pi_X)} [ v(pi_{<=X}) - v(pi_{<X}) ]                        (Eq. 7)

This module knows nothing about SCMs or networks: it only aggregates a value function v over the 2^n
coalitions of n players. Both the SCM oracle (scm.py) and the network adaptation (cf_shapley.py) build
the vector of coalition values v and call into here, so the Shapley step is shared and tested once.

Coalitions are bitmasks: coalition Z <-> integer m in [0, 2^n), bit i of m set <=> player i in Z.
"""
import itertools
import math
from typing import Callable, Hashable, Iterable, Sequence

import numpy as np


def shapley_weight(k: int, n: int) -> float:
    """w(k) = k! (n-k-1)! / n!: probability that, under a uniform ordering of n players, the set of
    players preceding a fixed player is one particular set of size k (App. B.3, p. 31)."""
    return math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)


def coalition_sizes(n: int) -> np.ndarray:
    """|Z| for every bitmask Z in [0, 2^n)."""
    masks = np.arange(2 ** n)
    return ((masks[:, None] >> np.arange(n)) & 1).sum(1)


def shapley_weight_matrix(n: int) -> np.ndarray:
    """W (2^n x n) with phi = v @ W for any value vector v indexed by bitmask.

    Eq. 7 is equivalent to phi_i = sum_{S not containing i} w(|S|) (v(S u {i}) - v(S)). Collecting the
    coefficient of each v(Z): +w(|Z|-1) if i in Z (Z plays S u {i}), -w(|Z|) if i not in Z (Z plays S).
    """
    sizes = coalition_sizes(n)
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1 # bitmasks indicating different subsets
    w = np.array([shapley_weight(k, n) for k in range(n)]) # weights so that you can do weighted avg of NTE
    plus = w[np.clip(sizes - 1, 0, n - 1)][:, None]
    minus = w[np.clip(sizes, 0, n - 1)][:, None]
    return np.where(bits == 1, plus, -minus)


def shapley_values(v: np.ndarray) -> np.ndarray:
    """Exact Eq. 7 for value vector(s) v of shape (..., 2^n). Returns shape (..., n)."""
    n = int(round(math.log2(v.shape[-1])))
    assert 2 ** n == v.shape[-1], "last axis must have length 2^n"
    return v @ shapley_weight_matrix(n)


def marginal_moments(v: np.ndarray):
    """First and second moments of the Shapley marginal Delta_i = v(pi_{<=i}) - v(pi_{<i}) under a uniform
    ordering pi, for value vector(s) v of shape (..., 2^n). Returns (E[Delta], E[Delta^2]), each (..., n).

    E[Delta] is Eq. 7. E[Delta^2] is what the extended L3 Shapley value (Def. A.16) needs for its variance.
    """
    n = int(round(math.log2(v.shape[-1])))
    sizes = coalition_sizes(n)
    w = np.array([shapley_weight(k, n) for k in range(n)])
    m1 = np.zeros(v.shape[:-1] + (n,))
    m2 = np.zeros(v.shape[:-1] + (n,))
    masks = np.arange(2 ** n)
    for i in range(n):
        without = masks[(masks >> i) & 1 == 0]
        marg = v[..., without | (1 << i)] - v[..., without]
        wi = w[sizes[without]]
        m1[..., i] = (marg * wi).sum(-1)
        m2[..., i] = (marg ** 2 * wi).sum(-1)
    return m1, m2


def shapley_by_permutations(value_fn: Callable[[frozenset], float], players: Sequence[Hashable],
                            permutations: Iterable[Sequence[Hashable]] = None) -> dict:
    """Eq. 7 read literally: average v(pi_{<=X}) - v(pi_{<X}) over orderings pi.

    With permutations=None, averages over all n! orderings (exact). Otherwise averages over the given
    orderings (the Monte Carlo estimator of App. C.2.3 / C.3.2). Used in tests as an independent check of
    the weight-matrix form, and usable directly when n is too large to enumerate 2^n coalitions.
    """
    perms = itertools.permutations(players) if permutations is None else permutations
    cache = {}

    def v(s):
        if s not in cache:
            cache[s] = value_fn(s)
        return cache[s]

    total = {p: 0.0 for p in players}
    count = 0
    for pi in perms:
        before = frozenset()
        for p in pi:
            after = before | {p}
            total[p] += v(after) - v(before)
            before = after
        count += 1
    return {p: total[p] / count for p in players}


def sample_permutations(players: Sequence[Hashable], k: int, rng: np.random.Generator):
    """k orderings drawn uniformly from Pi_X."""
    return [[players[j] for j in rng.permutation(len(players))] for _ in range(k)]


# ---------------------------------------------------------------------------------------------------------
# Monte Carlo Shapley values by sampling coalitions
# ---------------------------------------------------------------------------------------------------------
# Owen's multilinear form of the Shapley value:
#   phi_i = E_{q ~ Unif[0,1]} E_{S ~ Bern(q)^{N \ {i}}} [ v(S ∪ {i}) - v(S) ]
# Draw q uniformly, then put each other player in S independently with probability q. The probability of a
# given S of size k is the integral of q^k (1-q)^(n-1-k) over [0,1] = k! (n-1-k)! / n!, the Shapley weight.
# Each player gets its own independent draws.


def sample_coalitions(n: int, i: int, m: int, rng: np.random.Generator) -> np.ndarray:
    r"""m coalitions S ⊆ N \ {i} for player i, as an (m, n) bool array (column i always False).

    Each row: q ~ Unif[0,1], then each player j != i is in S with probability q."""
    S = rng.random((m, n)) < rng.random((m, 1))
    S[:, i] = False
    return S
