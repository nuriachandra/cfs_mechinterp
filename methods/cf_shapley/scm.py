"""Counterfactual Shapley values (L3 SVs) on an explicit structural causal model.

A direct implementation of Lee, Plecko, Bareinboim, "Improving Causal Explanations", Technical Report
R-135, May 2026 (https://causalai.net/r135.pdf). Every public function names the definition or equation
it implements; IMPLEMENTATION.md quotes the paper next to each one.

This is the *oracle* setting of the paper: the SCM M is known, so L3 SVs are computed exactly (or by
Monte Carlo, Eq. 6) rather than bounded. The network adaptation in cf_shapley.py is the same computation
with the SCM given by a neural network's forward pass.

Conventions
  * An SCM has exogenous factors and structural equations. A factor is either a discrete distribution
    {value: prob} or a sampler callable(rng) -> value (continuous). A factor key may be a tuple of names,
    whose values are then tuples, for jointly distributed (confounded) exogenous variables.
  * Equations are evaluated in insertion order, which must be topological (a recursive SCM).
    Each equation is f(values) -> value, where `values` holds every exogenous value and every
    endogenous value computed so far.
  * A unit u is a dict {exogenous name: value}. Distributions over units are lists of (u, prob).
"""
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .shapley import marginal_moments, shapley_values

Unit = Dict[str, Any]
UnitDist = List[Tuple[Unit, float]]


# ----------------------------------------------------------------------------------------------------
# SCM  M = <V, U, F, P(u)>   (Preliminaries, p. 2)
# ----------------------------------------------------------------------------------------------------

@dataclass
class SCM:
    exogenous: Dict[Any, Any]
    equations: Dict[str, Callable[[Mapping[str, Any]], Any]]
    name: str = ""

    @property
    def endogenous(self) -> List[str]:
        return list(self.equations)

    @property
    def exogenous_names(self) -> List[str]:
        names = []
        for key in self.exogenous:
            names.extend(key if isinstance(key, tuple) else [key])
        return names

    # --- potential outcomes ---------------------------------------------------------------------
    def solve(self, u: Unit, do: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """All variables in the submodel M_x at unit u: the solution V_x(u). do=None is the factual world."""
        do = do or {}
        unknown = set(do) - set(self.equations)
        assert not unknown, f"can only intervene on endogenous variables, got {unknown}"
        values = dict(u)
        for var, f in self.equations.items():
            values[var] = do[var] if var in do else f(values)
        return values

    def potential_outcome(self, var: str, u: Unit, do: Optional[Mapping[str, Any]] = None):
        """Y_x(u): the value of `var` in unit u under do(X = x)."""
        return self.solve(u, do)[var]

    # --- P(U) --------------------------------------------------------------------------------------
    def is_discrete(self) -> bool:
        return all(isinstance(d, Mapping) for d in self.exogenous.values())

    def enumerate_units(self) -> UnitDist:
        """Every u in Dom(U) with P(u) > 0, for discrete factors."""
        assert self.is_discrete(), "enumeration needs discrete exogenous factors; use sample_units"
        keys = list(self.exogenous)
        out = []
        for combo in itertools.product(*(self.exogenous[k].items() for k in keys)):
            u, p = {}, 1.0
            for key, (val, prob) in zip(keys, combo):
                p *= prob
                if isinstance(key, tuple):
                    u.update(zip(key, val))
                else:
                    u[key] = val
            if p > 0:
                out.append((u, p))
        return out

    def sample_units(self, n: int, rng: np.random.Generator) -> UnitDist:
        """n i.i.d. draws u ~ P(U), each with weight 1/n (Monte Carlo form of Eq. 6)."""
        out = []
        for _ in range(n):
            u = {}
            for key, dist in self.exogenous.items():
                if isinstance(dist, Mapping):
                    vals = list(dist)
                    val = vals[rng.choice(len(vals), p=np.array([dist[v] for v in vals], dtype=float))]
                else:
                    val = dist(rng)
                if isinstance(key, tuple):
                    u.update(zip(key, val))
                else:
                    u[key] = val
            out.append((u, 1.0 / n))
        return out


# ----------------------------------------------------------------------------------------------------
# Why-query  Why(Y = y | e; X)   (Def. 2.2, Def. A.8)
# ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class WhyQuery:
    """Why(Y = y | e; X): explain Y = y given evidence E = e, in terms of explanatory variables X.

    Def. A.8 requires {Y} subset of E, and X subset of V minus {Y}.
    """
    outcome: str
    evidence: Mapping[str, Any]
    explanatory: Tuple[str, ...]

    def __post_init__(self):
        assert self.outcome in self.evidence, "Def. A.8: the explanandum Y must be part of the evidence"
        assert self.outcome not in self.explanatory, "Def. 2.2: X must exclude Y"
        assert len(set(self.explanatory)) == len(self.explanatory)

    @property
    def y(self):
        return self.evidence[self.outcome]


def evidence_probability(scm: SCM, evidence: Mapping[str, Any]) -> float:
    """P(E = e) under P(U)."""
    return sum(p for u, p in scm.enumerate_units()
               if all(scm.solve(u)[k] == v for k, v in evidence.items()))


def posterior(scm: SCM, evidence: Mapping[str, Any]) -> UnitDist:
    """Abduction: P(U = u | e) proportional to P(u) * 1[V(u) agrees with e] (App. A.8, 'abduction weights').

    Evidence keys must be endogenous (E subset of V, Def. A.8).
    """
    assert set(evidence) <= set(scm.equations), "evidence must be on endogenous variables"
    consistent = []
    for u, p in scm.enumerate_units():
        values = scm.solve(u)
        if all(values[k] == v for k, v in evidence.items()):
            consistent.append((u, p))
    total = sum(p for _, p in consistent)
    assert total > 0, "evidence has probability zero under P(U)"
    return [(u, p / total) for u, p in consistent]


# ----------------------------------------------------------------------------------------------------
# Natural total effect   (Def. 3.1, Eqs. 5 and 6)
# ----------------------------------------------------------------------------------------------------

def nte_unit(scm: SCM, Z: Sequence[str], outcome: str, u_prime: Unit, u: Unit) -> float:
    """NTE(Z, Y | u' -> u) = Y_{Z(u)}(u) - Y_{Z(u')}(u)          (Eq. 5)

    Z(u) is the value Z takes in the factual world of unit u; Y_{Z(u')}(u) is Y in unit u with Z set to the
    values it takes in the baseline unit u'. Variables outside Z keep responding inside unit u.
    """
    actual, baseline = scm.solve(u), scm.solve(u_prime)
    y_actual = scm.potential_outcome(outcome, u, {z: actual[z] for z in Z})
    y_baseline = scm.potential_outcome(outcome, u, {z: baseline[z] for z in Z})
    return y_actual - y_baseline


def _units_and_baselines(scm, query, units, baselines):
    units = posterior(scm, query.evidence) if units is None else units
    baselines = scm.enumerate_units() if baselines is None else baselines
    return units, baselines


def nte(scm: SCM, Z: Sequence[str], query: WhyQuery, units: UnitDist = None,
        baselines: UnitDist = None) -> float:
    """NTE(Z, Y | e) = E_{u ~ P(U|e), u' ~ P(U)} [ NTE(Z, Y | u' -> u) ]          (Eq. 6)

    units defaults to the exact posterior P(U | e); baselines defaults to the exact P(U). Either can be
    replaced by a sample (Monte Carlo, as the paper allows 'When M is known') or by a point mass, which
    gives the fixed-(u, u') quantities of App. B.3.
    """
    units, baselines = _units_and_baselines(scm, query, units, baselines)
    return sum(pu * pb * nte_unit(scm, Z, query.outcome, ub, u) for u, pu in units for ub, pb in baselines)


def _baseline_groups(scm: SCM, X: Sequence[str], baselines: UnitDist):
    """Collapse P(U) to the baseline distribution over X(u').

    Y_{Z(u')}(u) depends on u' only through Z(u'), a sub-tuple of X(u'), so baselines u' with the same
    X(u') give identical NTEs. This is the baseline distribution P_B induced by u' ~ P(U) (Sec. 2.1, D4).
    It is an exact regrouping of Eq. 6, not an approximation.
    """
    groups: Dict[tuple, float] = {}
    for ub, pb in baselines:
        values = scm.solve(ub)
        key = tuple(values[x] for x in X)
        groups[key] = groups.get(key, 0.0) + pb
    return list(groups.items())


def unit_coalition_values(scm: SCM, query: WhyQuery, u: Unit, x_baseline: Sequence[Any]) -> np.ndarray:
    """v_{u,u'}(Z) = NTE(Z, Y | u' -> u) for every coalition Z of X (bitmask order), given X(u') = x_baseline."""
    X = query.explanatory
    actual = scm.solve(u)
    n = len(X)
    v = np.zeros(2 ** n)
    for m in range(2 ** n):
        Z = [i for i in range(n) if m >> i & 1]
        y_actual = scm.potential_outcome(query.outcome, u, {X[i]: actual[X[i]] for i in Z})
        y_base = scm.potential_outcome(query.outcome, u, {X[i]: x_baseline[i] for i in Z})
        v[m] = y_actual - y_base
    return v


def coalition_values(scm: SCM, query: WhyQuery, units: UnitDist = None, baselines: UnitDist = None):
    """The value function v(Z) = NTE(Z, Y | e) of Def. 3.2 for all 2^|X| coalitions.

    Returns (v_bar, per_pair, pair_weights): v_bar[m] = Eq. 6 for coalition m; per_pair[k, m] is the unit-level
    NTE for the k-th (u, X(u')) pair, with probability pair_weights[k] = P(u|e) P(X(u')).
    """
    units, baselines = _units_and_baselines(scm, query, units, baselines)
    groups = _baseline_groups(scm, query.explanatory, baselines)
    rows, weights = [], []
    for u, pu in units:
        for x_base, pb in groups:
            rows.append(unit_coalition_values(scm, query, u, x_base))
            weights.append(pu * pb)
    per_pair, weights = np.array(rows), np.array(weights)
    v_bar = weights @ per_pair
    return v_bar, per_pair, weights


# ----------------------------------------------------------------------------------------------------
# Counterfactual Shapley value   (Def. 3.2, Eq. 7) and its extension (Def. A.16)
# ----------------------------------------------------------------------------------------------------

@dataclass
class ShapleyResult:
    players: Tuple[str, ...]
    phi: np.ndarray                      # E[Delta_X]: the L3 SV of Def. 3.2
    var: np.ndarray                      # Var[Delta_X]: the second component of Def. A.16
    v: np.ndarray                        # v(Z) = NTE(Z, Y | e) for every bitmask Z

    def __getitem__(self, player: str) -> float:
        return float(self.phi[self.players.index(player)])

    def as_dict(self) -> Dict[str, float]:
        return {p: float(x) for p, x in zip(self.players, self.phi)}

    def extended(self, player: str) -> Tuple[float, float]:
        """Phi^{L3}_X = (E[Delta_X], Var[Delta_X])   (Def. A.16)."""
        i = self.players.index(player)
        return float(self.phi[i]), float(self.var[i])


def counterfactual_shapley(scm: SCM, query: WhyQuery, units: UnitDist = None,
                           baselines: UnitDist = None) -> ShapleyResult:
    """phi^{L3}_X(M, w) = E_{pi ~ Unif(Pi_X)} [ v(pi_{<=X}) - v(pi_{<X}) ],  v(Z) = NTE(Z, Y | e)   (Eq. 7)

    Also returns Var[Delta_X] over (pi, u ~ P(U|e), u' ~ P(U)) for the extended L3 SV (Def. A.16).
    """
    v_bar, per_pair, weights = coalition_values(scm, query, units, baselines)
    phi = shapley_values(v_bar)
    m1, m2 = marginal_moments(per_pair)
    second = weights @ m2
    assert np.allclose(weights @ m1, phi)
    var = np.maximum(second - phi ** 2, 0.0)
    return ShapleyResult(tuple(query.explanatory), phi, var, v_bar)


# ----------------------------------------------------------------------------------------------------
# Functional dependence   (Def. 2.3) -- the causal quantity the desiderata are stated in
# ----------------------------------------------------------------------------------------------------

def functional_dependence(scm: SCM, outcome: str, x_var: str, u: Unit, x_prime: Any,
                          z_prime: Mapping[str, Any] = None) -> float:
    """c^M(b) = Y_{z'}(u) - Y_{z', x'}(u) for baseline b = (x', z')          (Eq. 4)"""
    z_prime = dict(z_prime or {})
    assert x_var not in z_prime
    return (scm.potential_outcome(outcome, u, z_prime)
            - scm.potential_outcome(outcome, u, {**z_prime, x_var: x_prime}))


# ----------------------------------------------------------------------------------------------------
# Comparison quantities used in the paper's examples: L1 / L2 SVs (Eqs. 36, 37) and PN (Eq. 40)
# ----------------------------------------------------------------------------------------------------

def _expectation(scm, outcome, units, do=None, condition=None):
    num = den = 0.0
    for u, p in units:
        values = scm.solve(u, do)
        if condition and any(values[k] != v for k, v in condition.items()):
            continue
        num += p * values[outcome]
        den += p
    assert den > 0, "conditioning event has probability zero"
    return num / den


def observational_shapley(scm: SCM, query: WhyQuery) -> ShapleyResult:
    """L1 SV (SHAP): Shapley value of v_L1(Z) = E[Y | Z = z], z the observed values of Z  (Eq. 36)."""
    return _layer_shapley(scm, query, observational=True)


def interventional_shapley(scm: SCM, query: WhyQuery) -> ShapleyResult:
    """L2 SV (do-SHAP): Shapley value of v_L2(Z) = E[Y | do(Z = z)], z the observed values of Z  (Eq. 37)."""
    return _layer_shapley(scm, query, observational=False)


def _layer_shapley(scm, query, observational):
    X = query.explanatory
    assert set(X) <= set(query.evidence), "L1/L2 value functions need the observed value of every X"
    units = scm.enumerate_units()
    n = len(X)
    v = np.zeros(2 ** n)
    for m in range(2 ** n):
        z = {X[i]: query.evidence[X[i]] for i in range(n) if m >> i & 1}
        v[m] = (_expectation(scm, query.outcome, units, condition=z) if observational
                else _expectation(scm, query.outcome, units, do=z))
    return ShapleyResult(tuple(X), shapley_values(v), np.full(n, np.nan), v)


def probability_of_necessity(scm: SCM, query: WhyQuery, x_var: str, x_prime: Any) -> float:
    """PN(x, y | e) = P(Y_{x'} != y | e)          (Eq. 40, with e the query's evidence)."""
    return sum(p for u, p in posterior(scm, query.evidence)
               if scm.potential_outcome(query.outcome, u, {x_var: x_prime}) != query.y)


# ----------------------------------------------------------------------------------------------------
# Bounding algorithm   (Alg. 1) over a finite, explicitly given model family
# ----------------------------------------------------------------------------------------------------

def bound_counterfactual_shapley(candidates: Sequence[SCM], query: WhyQuery, x_var: str):
    """Alg. 1 with Omega_hat(T, G) given as a finite list of SCMs already known to fit the data and diagram.

    Returns ([phi_minus, phi_plus], per_candidate phi). Candidates inconsistent with the evidence are dropped,
    as in the consistency filtering of App. C.3.3. The paper's NCM optimization (Eq. 8) searches a continuous
    family; with a finite family the arg min / arg max of Alg. 1 lines 3-4 is an exhaustive search.
    """
    values = [counterfactual_shapley(scm, query)[x_var] for scm in candidates
              if evidence_probability(scm, query.evidence) > 0]
    assert values, "no candidate model is consistent with the evidence"
    return (min(values), max(values)), values
