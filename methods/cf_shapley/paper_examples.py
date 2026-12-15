"""SCMs transcribed from the examples of R-135 (Lee, Plecko, Bareinboim, 2026). Used by the unit tests.

Each builder cites the example, figure or equation it transcribes. Bern(p) means P(U = 1) = p.
"""
from .scm import SCM, WhyQuery


def bern(p):
    return {1: p, 0: 1 - p}


def cat(probs):
    return {k: p for k, p in enumerate(probs) if p > 0}


# --- Fig. 1: two SCMs with identical L1 and L2 distributions -----------------------------------------

def betting_game() -> SCM:
    """Fig. 1(a), Ex. 1.1: U_X, U_Y ~ Bern(0.5); X := U_X; Y := X xor U_Y."""
    return SCM({"UX": bern(0.5), "UY": bern(0.5)},
               {"X": lambda v: v["UX"], "Y": lambda v: v["X"] ^ v["UY"]}, "betting game")


def coin_flips() -> SCM:
    """Fig. 1(b), Ex. 1.2: U_X, U_Y ~ Bern(0.5); X := U_X; Y := U_Y."""
    return SCM({"UX": bern(0.5), "UY": bern(0.5)},
               {"X": lambda v: v["UX"], "Y": lambda v: v["UY"]}, "coin flips")


FIG1_QUERY = WhyQuery("Y", {"X": 1, "Y": 1}, ("X",))   # Alice bets heads (X = 1) and wins (Y = 1)


# --- Ex. 2.1 / Fig. 3 / App. A.9: Alice's startup funding --------------------------------------------

def startup() -> SCM:
    """App. A.9: U_i ~ Bern(0.05) for i in {1,2,3,6}; U_7 ~ Bern(0.95); U_j^k ~ Bern(0.95) if k = 3 else
    Bern(0.05) for j in {4,5}, k in {1,2,3};  X_i = U_i (i in {1,2,3,6,7});
    X_j = (X1 or U_j^1) and ((X2 xor U3) or U_j^2) and U_j^3 (j in {4,5});  Y = 8 X4 + X5 + X6 X7.
    11 exogenous variables, 2^11 = 2048 units (App. B.3)."""
    exo = {f"U{i}": bern(0.05) for i in (1, 2, 3, 6)}
    exo["U7"] = bern(0.95)
    for j in (4, 5):
        for k in (1, 2, 3):
            exo[f"U{j}_{k}"] = bern(0.95 if k == 3 else 0.05)

    def pitch(j):
        return lambda v: int((v["X1"] or v[f"U{j}_1"]) and ((v["X2"] ^ v["U3"]) or v[f"U{j}_2"])
                             and v[f"U{j}_3"])

    eq = {f"X{i}": (lambda i: lambda v: v[f"U{i}"])(i) for i in (1, 2, 3, 6, 7)}
    eq["X4"], eq["X5"] = pitch(4), pitch(5)
    eq["Y"] = lambda v: 8 * v["X4"] + v["X5"] + v["X6"] * v["X7"]
    return SCM(exo, eq, "startup funding")


STARTUP_X = tuple(f"X{i}" for i in range(1, 8))
# w = Why(Y=10 | X_{1:7}=1, Y=10; X_{1:7})  (Sec. 2.1)
STARTUP_QUERY = WhyQuery("Y", {**{x: 1 for x in STARTUP_X}, "Y": 10}, STARTUP_X)


# --- App. A.7: normality examples --------------------------------------------------------------------

def forest_fire() -> SCM:
    """Ex. A.10: X1 = U1 ~ Bern(0.01) (lightning), X2 = U2 ~ Bern(0.99) (oxygen), Y = X1 and X2."""
    return SCM({"U1": bern(0.01), "U2": bern(0.99)},
               {"X1": lambda v: v["U1"], "X2": lambda v: v["U2"], "Y": lambda v: v["X1"] & v["X2"]})


def team_selection() -> SCM:
    """Ex. A.11, Eqs. 18-19: U1 ~ Cat([0.97, 0.02, 0.01]), U2 ~ Cat([0.01, 0.01, 0.98]);
    X_i = U_i; Y = 1[X1 > 0] and 1[X2 > 0]."""
    return SCM({"U1": cat([0.97, 0.02, 0.01]), "U2": cat([0.01, 0.01, 0.98])},
               {"X1": lambda v: v["U1"], "X2": lambda v: v["U2"],
                "Y": lambda v: int(v["X1"] > 0 and v["X2"] > 0)})


def guessing_game() -> SCM:
    """Ex. A.12, Eq. 20: U1 ~ Cat10([0.9, 0.1, 0, ...]) (Alice), U2 ~ Unif({0..9}) (Bob),
    U3 ~ Cat10([0.19, 0.09, ..., 0.09]) (Carol); X_i = U_i; Y = 1[X1 = 0 and X2 = 0 and X3 = 0]."""
    return SCM({"U1": cat([0.9, 0.1] + [0] * 8), "U2": cat([0.1] * 10), "U3": cat([0.19] + [0.09] * 9)},
               {"X1": lambda v: v["U1"], "X2": lambda v: v["U2"], "X3": lambda v: v["U3"],
                "Y": lambda v: int(v["X1"] == 0 and v["X2"] == 0 and v["X3"] == 0)})


# --- Ex. A.13: linear SCM (Shapley cancellation) -----------------------------------------------------

def linear(alpha, beta, gamma, noise) -> SCM:
    """Eq. 25: X1 = u1, X2 = gamma x1 + u2, Y = alpha x1 + beta x2 + u3, with independent zero-mean noise.
    `noise` is a discrete zero-mean distribution {value: prob} or a sampler rng -> value."""
    return SCM({"U1": noise, "U2": noise, "U3": noise},
               {"X1": lambda v: v["U1"],
                "X2": lambda v: gamma * v["X1"] + v["U2"],
                "Y": lambda v: alpha * v["X1"] + beta * v["X2"] + v["U3"]})


# --- App. B.1 / B.4: counterexample SCMs ---------------------------------------------------------------

def chain() -> SCM:
    """Eq. 33: X = U_X ~ Bern(0.5), Z = X, Y = Z."""
    return SCM({"UX": bern(0.5)}, {"X": lambda v: v["UX"], "Z": lambda v: v["X"], "Y": lambda v: v["Z"]})


def fork() -> SCM:
    """Eq. 34: Z = U_Z, X = Z, Y = Z.  (U_Z ~ Bern(0.5); the paper leaves P(U_Z) unspecified.)"""
    return SCM({"UZ": bern(0.5)}, {"Z": lambda v: v["UZ"], "X": lambda v: v["Z"], "Y": lambda v: v["Z"]})


def spurious() -> SCM:
    """Ex. B.2, Eq. 44: X1 := U, X2 := U, U ~ Bern(0.5), Y := X2."""
    return SCM({"U": bern(0.5)}, {"X1": lambda v: v["U"], "X2": lambda v: v["U"], "Y": lambda v: v["X2"]})


def or_chain() -> SCM:
    """Ex. B.3 / B.4, Eqs. 45 and 50: X1 := U1, X2 := X1 or U2, U1, U2 ~ Bern(0.5), Y := X2."""
    return SCM({"U1": bern(0.5), "U2": bern(0.5)},
               {"X1": lambda v: v["U1"], "X2": lambda v: v["X1"] | v["U2"], "Y": lambda v: v["X2"]})


def funding_overdetermination() -> SCM:
    """Ex. B.5, Eq. 51: X4 := U4, X5 := U5, U4, U5 ~ Bern(0.95), Y := 1[X4 = 1 or X5 = 1]."""
    return SCM({"U4": bern(0.95), "U5": bern(0.95)},
               {"X4": lambda v: v["U4"], "X5": lambda v: v["U5"], "Y": lambda v: int(v["X4"] or v["X5"])})


def ai_grant() -> SCM:
    """Ex. B.6, Eq. 55: X6 := U6, X7 := U7, P(U6 = 1) = 0.05, P(U7 = 1) = 0.95, Y := X6 and X7."""
    return SCM({"U6": bern(0.05), "U7": bern(0.95)},
               {"X6": lambda v: v["U6"], "X7": lambda v: v["U7"], "Y": lambda v: v["X6"] & v["X7"]})


def series_a_vs_angel() -> SCM:
    """Ex. B.7, Eq. 56: X4 := U4, X5 := U5, U4, U5 ~ Bern(0.95), Y := 8 X4 + X5."""
    return SCM({"U4": bern(0.95), "U5": bern(0.95)},
               {"X4": lambda v: v["U4"], "X5": lambda v: v["U5"], "Y": lambda v: 8 * v["X4"] + v["X5"]})
