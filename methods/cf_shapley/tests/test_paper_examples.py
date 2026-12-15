"""Unit tests built from the worked examples of R-135 (Lee, Plecko, Bareinboim, "Improving Causal Explanations").

Every test names the example, table or equation it comes from. Numbers the paper prints are checked to
the precision it prints them (2 or 3 decimals). Values derived by hand here, rather than printed in the
paper, are marked "derived" in the docstring.
"""
import itertools

import numpy as np
import pytest

from methods.cf_shapley import paper_examples as E
from methods.cf_shapley.scm import (WhyQuery, bound_counterfactual_shapley, counterfactual_shapley,
                                    functional_dependence, interventional_shapley, nte, nte_unit,
                                    observational_shapley, posterior, probability_of_necessity)

PRINTED = 0.005   # tolerance for values the paper prints to 2 decimals


@pytest.fixture(scope="module")
def startup():
    m = E.startup()
    return m, counterfactual_shapley(m, E.STARTUP_QUERY)


def alice_unit(m, **fixed):
    """The units consistent with Alice's evidence, optionally narrowed by exogenous values."""
    units = [u for u, _ in posterior(m, E.STARTUP_QUERY.evidence)]
    return [u for u in units if all(u[k] == v for k, v in fixed.items())]


# ====================================================================================================
# Sec. 1, Fig. 1 and Thm. 2.5: L1/L2 data cannot separate the betting game from the coin flips
# ====================================================================================================

def distribution(m, do=None):
    out = {}
    for u, p in m.enumerate_units():
        key = tuple(m.solve(u, do)[v] for v in m.endogenous)
        out[key] = out.get(key, 0.0) + p
    return out


def test_fig1_identical_L1_L2_distributions():
    """Fig. 1: 'Two scenarios with identical observational and interventional distributions'.
    Checks P(V) and P(V_z) for every Z subset of V and every z (the P_{L1:2} of Thm. 2.5)."""
    a, b = E.betting_game(), E.coin_flips()
    for r in range(3):
        for Z in itertools.combinations(["X", "Y"], r):
            for z in itertools.product([0, 1], repeat=r):
                do = dict(zip(Z, z))
                assert distribution(a, do) == pytest.approx(distribution(b, do))


def test_fig1_L3_separates_betting_game_from_coin_flips():
    """Ex. 1.1 / 1.2: Alice's bet causes her win (but-for test passes), Alice's coin does not cause Bob's.
    Derived: in the betting game the unit is U_Y = 0, so phi_X = P(X' = 0) * (1 - 0) = 0.5."""
    q = E.FIG1_QUERY
    assert counterfactual_shapley(E.betting_game(), q)["X"] == pytest.approx(0.5)
    assert counterfactual_shapley(E.coin_flips(), q)["X"] == pytest.approx(0.0)


def test_thm_2_5_L1_L2_shapley_cannot_separate_fig1():
    """Thm. 2.5 proof sketch: an L1:2-only EVA 'must assign the same value in both'. The L1 and L2 SVs do,
    and here both equal 0 (footnote 2: SHAP gives X zero 'because X is independent of Y')."""
    q = E.FIG1_QUERY
    for method in (observational_shapley, interventional_shapley):
        a, b = method(E.betting_game(), q)["X"], method(E.coin_flips(), q)["X"]
        assert a == pytest.approx(b) == pytest.approx(0.0)


def test_alg1_bounds_over_fig1_models():
    """Alg. 1 / Thm. 4.2 with Omega_hat = {betting game, coin flips}, two models fitting the same L1:2 data:
    bounds are valid (contain each model's value) and tight (endpoints attained), and contain zero."""
    (lo, hi), values = bound_counterfactual_shapley([E.betting_game(), E.coin_flips()], E.FIG1_QUERY, "X")
    assert (lo, hi) == pytest.approx((0.0, 0.5))
    assert all(lo <= v <= hi for v in values)


def test_eq16_nte_is_probability_weighted_pn():
    """Eqs. 11-16 (and Eq. 43): for binary X, Y observed at 1, NTE(X, Y | x, y) = P(x') PN(x, y | x, y)."""
    for m, q, x in [(E.betting_game(), E.FIG1_QUERY, "X"),
                    (E.forest_fire(), WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1", "X2")), "X1"),
                    (E.forest_fire(), WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1", "X2")), "X2")]:
        p_x0 = sum(p for u, p in m.enumerate_units() if m.solve(u)[x] == 0)
        assert nte(m, [x], q) == pytest.approx(p_x0 * probability_of_necessity(m, q, x, 0))


# ====================================================================================================
# Ex. 2.1 (startup funding): functional dependence, Sec. 2.1 items (1)-(4)
# ====================================================================================================

def test_startup_functional_dependence_but_for_values():
    """Sec. 2.1 (2): 'c(X1=0, empty) = 10 - 1 = 9' in a unit with U_j^1 = 0, and 'c(X4=0, empty) = 8 and
    c(X5:7=0, empty) = 1'."""
    m = E.startup()
    u = alice_unit(m, U4_1=0, U5_1=0)[0]
    assert functional_dependence(m, "Y", "X1", u, 0) == 9
    for u in alice_unit(m):
        assert functional_dependence(m, "Y", "X4", u, 0) == 8
        for x in ("X5", "X6", "X7"):
            assert functional_dependence(m, "Y", x, u, 0) == 1


def test_startup_non_causes_have_zero_functional_dependence():
    """Sec. 2.1 (1): for X3, 'c(x3', z') = 0 for all baselines'; for X2, 'c(x2', z') = 0 for all baselines'
    (by abduction U3 = 1 and U_j^2 = U_j^3 = 1 in every unit consistent with the evidence)."""
    m = E.startup()
    others = [x for x in E.STARTUP_X]
    for u in alice_unit(m):
        assert u["U3"] == 1 and all(u[f"U{j}_{k}"] == 1 for j in (4, 5) for k in (2, 3))
        for x in ("X2", "X3"):
            rest = [o for o in others if o != x]
            for r in range(len(rest) + 1):
                for Z in itertools.combinations(rest, r):
                    for z in itertools.product([0, 1], repeat=r):
                        assert functional_dependence(m, "Y", x, u, 0, dict(zip(Z, z))) == 0


# ====================================================================================================
# Sec. 3 and Table 2 / Table 3: the oracle counterfactual Shapley values of Alice's case
# ====================================================================================================

def test_startup_unit_count():
    """App. B.3: 'there are 2^11 = 2048 possible u settings, of which 4 are consistent with the observed v'."""
    m = E.startup()
    assert len(m.enumerate_units()) == 2048
    assert len(posterior(m, E.STARTUP_QUERY.evidence)) == 4


def test_sec3_single_variable_nte_grant_vs_background_check():
    """Sec. 3, after Eq. 6: 'The expected NTE for X6 is therefore 0.95. The background check (X7) yields an
    expected NTE of only 0.05 ... The gap of 0.90 between the NTEs reflects normality (D4)'."""
    m, q = E.startup(), E.STARTUP_QUERY
    n6, n7 = nte(m, ["X6"], q), nte(m, ["X7"], q)
    assert n6 == pytest.approx(0.95)
    assert n7 == pytest.approx(0.05)
    assert n6 - n7 == pytest.approx(0.90)


def test_table2_oracle_values(startup):
    """Table 2 (and the 'L3 SV (ours)' row of Table 3): Oracle L3 SV = 4.06, 0.00, 0.00, 4.29, 0.54, 0.93, 0.03."""
    _, r = startup
    np.testing.assert_allclose(r.phi, [4.06, 0.00, 0.00, 4.29, 0.54, 0.93, 0.03], atol=PRINTED)


def test_startup_desiderata(startup):
    """Sec. 2.1 / Table 1 'Expected' row: D1 phi2 = phi3 = 0; D2 phi1, phi4..7 != 0; D3 phi4 > phi5;
    D4 phi6 > phi7 (Thm. 3.3)."""
    _, r = startup
    assert r["X2"] == pytest.approx(0, abs=1e-12) and r["X3"] == pytest.approx(0, abs=1e-12)
    assert all(abs(r[x]) > 1e-3 for x in ("X1", "X4", "X5", "X6", "X7"))
    assert r["X4"] > r["X5"]
    assert r["X6"] > r["X7"]


def test_ex_b7_effect_scaling_ratio_in_startup(startup):
    """App. B.4.6: 'L3 SVs assign phi4 = 4.29 and phi5 = 0.54, with phi4/phi5 ~ 7.9 ~ 8'. The exact ratio is
    8 (X4 and X5 share their pitch mechanism and enter Y additively); 7.9 is 4.29 / 0.54 after rounding."""
    _, r = startup
    assert r["X4"] / r["X5"] == pytest.approx(8.0)
    assert round(r["X4"], 2) / round(r["X5"], 2) == pytest.approx(7.9, abs=0.05)


def test_startup_efficiency(startup):
    """Cor. A.18 (efficiency): sum_X phi_X = f(X) - f(empty), with f(empty) = NTE(empty) = 0."""
    m, r = startup
    assert r.v[0] == 0
    assert r.phi.sum() == pytest.approx(r.v[-1])
    assert r.v[-1] == pytest.approx(nte(m, list(E.STARTUP_X), E.STARTUP_QUERY))


# ====================================================================================================
# App. B.3, Tables 5 and 6: the computation for a fixed u' -> u pair
# ====================================================================================================

def table5_pair():
    m = E.startup()
    u = alice_unit(m, U4_1=0, U5_1=0)[0]
    zeros = {k: 0 for k in m.exogenous_names}
    return m, u, zeros


def test_table5_fixed_pair_value_for_x1():
    """Table 5: 'u' = (0, ..., 0) (all-zeros baseline) and u ... with U_4^1 = U_5^1 = 0', giving
    phi_X1(w | u, u') = 4.50."""
    m, u, zeros = table5_pair()
    r = counterfactual_shapley(m, E.STARTUP_QUERY, units=[(u, 1.0)], baselines=[(zeros, 1.0)])
    assert r["X1"] == pytest.approx(4.50, abs=PRINTED)


@pytest.mark.parametrize("Z, y_with_x1, y_without_x1", [
    ((), 1.0, 10.0), (("X4",), 1.0, 2.0), (("X5",), 1.0, 9.0), (("X6",), 0.0, 9.0),
    (("X4", "X5"), 1.0, 1.0), (("X5", "X6"), 0.0, 8.0), (("X4", "X5", "X6"), 0.0, 0.0),
    (("X2", "X3", "X5", "X6", "X7"), 0.0, 8.0),
])
def test_table5_rows(Z, y_with_x1, y_without_x1):
    """Table 5 rows: columns Y_{Z u {X1}}(u') and Y_{Z}(u') (outcome in u with the coalition at its u' values),
    and NTE = Y - that value, with Y = 10."""
    m, u, zeros = table5_pair()
    base = m.solve(zeros)
    for coalition, expected in ((Z + ("X1",), y_with_x1), (Z, y_without_x1)):
        assert m.potential_outcome("Y", u, {z: base[z] for z in coalition}) == expected
        assert nte_unit(m, coalition, "Y", zeros, u) == 10.0 - expected


def test_table6_fixed_pair_value_for_x2():
    """Table 6: every marginal for X2 (rehearsal) is 0, so phi_X2(w | u, u') = 0.00."""
    m, u, zeros = table5_pair()
    r = counterfactual_shapley(m, E.STARTUP_QUERY, units=[(u, 1.0)], baselines=[(zeros, 1.0)])
    assert r["X2"] == pytest.approx(0.0, abs=1e-12)


def test_b3_final_value_is_average_of_fixed_pair_values(startup):
    """App. B.3: 'phi_X1(w) = E_{u' ~ P(U), u ~ P(U|v)} [phi_X1(w | u, u')]'. Averaging fixed-pair values
    over the posterior and P(U) recovers 4.06."""
    m, r = startup
    # One representative u' per value of X(u'), carrying the total P(U) mass of that value (phi(w | u, u')
    # depends on u' only through X(u')); this keeps the double sum to 4 x <= 128 fixed-pair computations.
    reps = {}
    for ub, pb in m.enumerate_units():
        key = tuple(m.solve(ub)[x] for x in E.STARTUP_X)
        rep, mass = reps.get(key, (ub, 0.0))
        reps[key] = (rep, mass + pb)
    total = 0.0
    for u, pu in posterior(m, E.STARTUP_QUERY.evidence):
        for ub, pb in reps.values():
            phi = counterfactual_shapley(m, E.STARTUP_QUERY, units=[(u, 1.0)], baselines=[(ub, 1.0)])
            total += pu * pb * phi["X1"]
    assert total == pytest.approx(r["X1"])
    assert total == pytest.approx(4.06, abs=PRINTED)


# ====================================================================================================
# Lemma A.9: each Shapley marginal of the NTE is a functional dependence
# ====================================================================================================

@pytest.mark.parametrize("x", ["X1", "X4", "X6"])
def test_lemma_a9_marginal_nte_equals_functional_dependence(x):
    """Eq. 17: c(M, u, X, Y, b) = NTE(Z u {X}, Y | u' -> u) - NTE(Z, Y | u' -> u), with b = (X(u'), Z(u'))."""
    m = E.startup()
    rng = np.random.default_rng(0)
    all_units = m.enumerate_units()
    baselines = [all_units[i][0] for i in rng.choice(len(all_units), 40, replace=False)]
    rest = [o for o in E.STARTUP_X if o != x]
    for u in alice_unit(m):
        for ub in baselines:
            base = m.solve(ub)
            for r in range(len(rest) + 1):
                for Z in itertools.combinations(rest, r):
                    marginal = nte_unit(m, Z + (x,), "Y", ub, u) - nte_unit(m, Z, "Y", ub, u)
                    c = functional_dependence(m, "Y", x, u, base[x], {z: base[z] for z in Z})
                    assert marginal == c


# ====================================================================================================
# App. A.7: normality examples
# ====================================================================================================

def test_ex_a10_forest_fire_lightning_over_oxygen():
    """Ex. A.10: 'human intuition identifies lightning as the cause of the forest fire, not oxygen'.
    D4 requires phi_X1 > phi_X2 (P(X1 = 0) = 0.99 vs P(X2 = 0) = 0.01); both are but-for causes."""
    r = counterfactual_shapley(E.forest_fire(), WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1", "X2")))
    assert r["X1"] > r["X2"] > 0


def test_ex_a11_team_selection_experience_over_fitness():
    """Ex. A.11: 'Bob's amateur experience is the better explanation because lack of experience is far more
    typical in the applicant pool'."""
    r = counterfactual_shapley(E.team_selection(), WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1", "X2")))
    assert r["X1"] > r["X2"] > 0


def test_ex_a12_guessing_game_values():
    """Ex. A.12, Eqs. 21-23: phi_Alice = 0.039, phi_Bob = 0.515, phi_Carol = 0.429, so Bob > Carol > Alice."""
    q = WhyQuery("Y", {"X1": 0, "X2": 0, "X3": 0, "Y": 1}, ("X1", "X2", "X3"))
    r = counterfactual_shapley(E.guessing_game(), q)
    np.testing.assert_allclose(r.phi, [0.039, 0.515, 0.429], atol=5e-4)
    assert r["X2"] > r["X3"] > r["X1"]


# ====================================================================================================
# Ex. A.13 / Def. A.16 / Thm. A.17: linear SCM, cancellation, extended L3 SV
# ====================================================================================================

def linear_query(alpha, beta, gamma, x1, u2, u3):
    x2 = gamma * x1 + u2
    y = alpha * x1 + beta * x2 + u3
    return WhyQuery("Y", {"X1": x1, "X2": x2, "Y": y}, ("X1", "X2")), {"U1": x1, "U2": u2, "U3": u3}


@pytest.mark.parametrize("alpha, beta, gamma", [(1.0, 2.0, 0.5), (-0.7, 1.3, 2.0), (0.0, 1.0, 1.0)])
def test_ex_a13_closed_form(alpha, beta, gamma):
    """Eq. 27: phi_X1 = (2 alpha + beta gamma) / 2 * x1, for zero-mean noise. Exact, with the zero-mean
    discrete noise {-1, +1} so P(U) can be enumerated (Eq. 27 depends on the noise only through its mean)."""
    x1 = 1.0
    q, u = linear_query(alpha, beta, gamma, x1, u2=-1.0, u3=1.0)
    m = E.linear(alpha, beta, gamma, {-1.0: 0.5, 1.0: 0.5})
    r = counterfactual_shapley(m, q, units=[(u, 1.0)])
    assert r["X1"] == pytest.approx((2 * alpha + beta * gamma) / 2 * x1)


def test_ex_a13_monte_carlo_gaussian():
    """Eq. 6 'may be estimated via Monte Carlo sampling' when M is known: Gaussian noise, sampled baselines."""
    alpha, beta, gamma, x1 = 1.0, 2.0, 0.5, 1.5
    q, u = linear_query(alpha, beta, gamma, x1, u2=0.3, u3=-0.2)
    m = E.linear(alpha, beta, gamma, lambda rng: rng.normal())
    baselines = m.sample_units(4000, np.random.default_rng(0))
    r = counterfactual_shapley(m, q, units=[(u, 1.0)], baselines=baselines)
    assert r["X1"] == pytest.approx((2 * alpha + beta * gamma) / 2 * x1, abs=0.1)


def test_ex_a13_cancellation_and_extended_value():
    """Ex. A.13: 'When alpha = -beta gamma / 2, we have phi_X1 = 0 despite X1 having both nonzero total effect
    (alpha + beta gamma) and direct effect alpha'. Thm. A.17: the extended value (E, Var) is still nonzero."""
    beta, gamma = 2.0, 1.0
    alpha = -beta * gamma / 2
    q, u = linear_query(alpha, beta, gamma, 1.0, u2=0.0, u3=0.0)
    m = E.linear(alpha, beta, gamma, {-1.0: 0.5, 1.0: 0.5})
    r = counterfactual_shapley(m, q, units=[(u, 1.0)])
    mean, var = r.extended("X1")
    assert mean == pytest.approx(0.0, abs=1e-12)
    assert alpha + beta * gamma != 0 and alpha != 0
    assert var > 0


def test_def_a16_variance_zero_for_non_causes(startup):
    """Thm. A.17 proof: Phi = 0 'iff all unit-level marginal NTE contributions vanish pointwise' -- so the
    non-causes X2, X3 get variance 0, the causes positive variance."""
    _, r = startup
    assert r.extended("X2") == pytest.approx((0, 0), abs=1e-12)
    assert r.extended("X3") == pytest.approx((0, 0), abs=1e-12)
    assert all(r.extended(x)[1] > 0 for x in ("X1", "X4", "X5", "X6", "X7"))


# ====================================================================================================
# Prop. A.19: when L1, L2 and L3 SVs coincide
# ====================================================================================================

def test_prop_a19_coincide_under_conditions():
    """Prop. A.19(b): f_Y noiseless, no causation and no confounding among X => phi^L1 = phi^L2 = phi^L3.
    Ex. B.7 (Y = 8 X4 + X5, independent X4, X5) meets (i)-(iii). Derived values: phi4 = 8 * 0.05 = 0.4,
    phi5 = 0.05 (additive Y, so each phi is the coefficient times P(X' = 0))."""
    m = E.series_a_vs_angel()
    q = WhyQuery("Y", {"X4": 1, "X5": 1, "Y": 9}, ("X4", "X5"))
    l1, l2, l3 = (f(m, q).phi for f in (observational_shapley, interventional_shapley, counterfactual_shapley))
    np.testing.assert_allclose(l1, l2)
    np.testing.assert_allclose(l2, l3)
    np.testing.assert_allclose(l3, [0.4, 0.05])


def test_prop_a19_confounding_breaks_L1_equals_L2():
    """Prop. A.19 needs (iii) for L1 = L2. Ex. B.2 (X1, X2 share U) violates it: L1 gives 0.5, L2 = L3 = 0."""
    m = E.spurious()
    q = WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1",))
    assert observational_shapley(m, q)["X1"] == pytest.approx(0.5)
    assert interventional_shapley(m, q)["X1"] == pytest.approx(0.0)
    assert counterfactual_shapley(m, q)["X1"] == pytest.approx(0.0)


# ====================================================================================================
# App. B.1 and B.4: counterexamples to prior methods
# ====================================================================================================

def test_b1_chain_and_fork():
    """Eqs. 33-34: in the chain X -> Z -> Y, X causes Y ('changing X from 1 to 0 changes Y from 1 to 0 via Z');
    in the fork X <- Z -> Y, 'X does not cause Y', so phi_X = 0."""
    chain = counterfactual_shapley(E.chain(), WhyQuery("Y", {"X": 1, "Z": 1, "Y": 1}, ("X", "Z")))
    fork = counterfactual_shapley(E.fork(), WhyQuery("Y", {"X": 1, "Z": 1, "Y": 1}, ("X", "Z")))
    assert chain["X"] > 0
    assert fork["X"] == pytest.approx(0.0)


def test_ex_b2_spurious():
    """Ex. B.2: 'E[Y | X1 = 1] - E[Y] = 0.5. The Shapley value phi^L1_X1 = 0.5 assigns non-zero attribution to X1
    despite it not causing Y'; 'L2 and L3 SVs both correctly assign phi^L2_X1 = phi^L3_X1 = 0'."""
    m = E.spurious()
    q = WhyQuery("Y", {"X1": 1, "Y": 1}, ("X1",))
    assert observational_shapley(m, q)["X1"] == pytest.approx(0.5)
    assert interventional_shapley(m, q)["X1"] == pytest.approx(0.0)
    assert counterfactual_shapley(m, q)["X1"] == pytest.approx(0.0)


def test_ex_b3_negative_chain():
    """Ex. B.3: in Alice's unit (U2 = 1), 'changing X1 from 1 to 0 would not change Y', so D1 requires phi_X1 = 0;
    L1 and L2 assign non-zero. (The paper prints 0.5 = E[Y|X1=1] - E[Y|X1=0]; with v(empty) = E[Y] = 0.75
    the Shapley value is 1 - 0.75 = 0.25, still non-zero.)"""
    m = E.or_chain()
    q = WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1",))
    unit = [({"U1": 1, "U2": 1}, 1.0)]
    assert counterfactual_shapley(m, q, units=unit)["X1"] == pytest.approx(0.0)
    assert observational_shapley(m, q)["X1"] == pytest.approx(0.25)
    assert interventional_shapley(m, q)["X1"] == pytest.approx(0.25)


def test_ex_b4_positive_chain_fixed_baseline_artifact():
    """Ex. B.4, unit u = (U1 = 1, U2 = 0): a fixed baseline u' = u gives 0 ('CF-Shapley fails D2'), u' = (0, 0)
    gives 1; the probability-weighted L3 SV is positive (derived: P(U1' = 0) = 0.5)."""
    m = E.or_chain()
    q = WhyQuery("Y", {"X1": 1, "X2": 1, "Y": 1}, ("X1",))
    u = {"U1": 1, "U2": 0}
    assert counterfactual_shapley(m, q, units=[(u, 1)], baselines=[(u, 1)])["X1"] == 0
    assert counterfactual_shapley(m, q, units=[(u, 1)], baselines=[({"U1": 0, "U2": 0}, 1)])["X1"] == 1
    assert counterfactual_shapley(m, q, units=[(u, 1)])["X1"] == pytest.approx(0.5)
    assert interventional_shapley(m, q)["X1"] > 0


def test_ex_b5_overdetermination():
    """Ex. B.5, Eqs. 52-54: 'PN(X4, Y | x, y) = 0 despite X4 being a cause of Y', whereas 'L3 SVs correctly assign
    phi4 != 0 and phi5 != 0'. Derived: by symmetry phi4 = phi5 = (1 - P(X4'=1 or X5'=1)) / 2 = 0.00125."""
    m = E.funding_overdetermination()
    q = WhyQuery("Y", {"X4": 1, "X5": 1, "Y": 1}, ("X4", "X5"))
    assert probability_of_necessity(m, q, "X4", 0) == 0
    r = counterfactual_shapley(m, q)
    assert r["X4"] == pytest.approx(r["X5"]) == pytest.approx(0.05 * 0.05 / 2)


def test_ex_b6_conjunctive():
    """Ex. B.6: a fixed all-zeros baseline (CF-Shapley) gives 'phi^CF_X6 = phi^CF_X7 = 0.5', violating D4;
    probability-weighted baselines give phi6 > phi7. Derived: phi6 = 0.92625, phi7 = 0.02625 (Table 3 prints
    0.93 and 0.03 for the full startup SCM, where X6 X7 enters Y additively)."""
    m = E.ai_grant()
    q = WhyQuery("Y", {"X6": 1, "X7": 1, "Y": 1}, ("X6", "X7"))
    u = posterior(m, q.evidence)
    fixed = counterfactual_shapley(m, q, units=u, baselines=[({"U6": 0, "U7": 0}, 1.0)])
    assert fixed["X6"] == pytest.approx(0.5) and fixed["X7"] == pytest.approx(0.5)
    r = counterfactual_shapley(m, q)
    np.testing.assert_allclose(r.phi, [0.92625, 0.02625])
    np.testing.assert_allclose(r.phi, [0.93, 0.03], atol=PRINTED)


def test_ex_b7_scaled_pn_is_binary():
    """Ex. B.7, Eqs. 57-58: 'PN(X4) = PN(X5) = 1' despite the eightfold effect difference; L3 SVs scale (phi4 > phi5)."""
    m = E.series_a_vs_angel()
    q = WhyQuery("Y", {"X4": 1, "X5": 1, "Y": 9}, ("X4", "X5"))
    assert probability_of_necessity(m, q, "X4", 0) == 1
    assert probability_of_necessity(m, q, "X5", 0) == 1
    r = counterfactual_shapley(m, q)
    assert r["X4"] == pytest.approx(8 * r["X5"])
