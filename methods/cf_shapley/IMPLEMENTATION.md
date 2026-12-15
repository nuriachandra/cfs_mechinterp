# Counterfactual Shapley values: implementation notes

This document explains how the code in `methods/cf_shapley/` implements the counterfactual Shapley value (L3 SV) from:

> Kai-Zhan Lee, Drago Plečko, Elias Bareinboim. *Improving Causal Explanations*. Technical Report R-135, Causal AI Lab, Columbia University, May 2026. <https://causalai.net/r135.pdf>

Each section quotes the paper and then names the code that implements the quoted text. Quotes are verbatim from the PDF. Math that the PDF typesets is transcribed into plain text, for example `Y_{Z(u')}(u)`. Section, equation and page numbers are the paper's own.

The last part of the document lists every unit test, the paper source it comes from, and what it checks.

## Contents

1. [Files](#1-files)
2. [The setting: SCMs, units, potential outcomes](#2-the-setting-scms-units-potential-outcomes)
3. [Why-queries and abduction](#3-why-queries-and-abduction)
4. [Functional dependence](#4-functional-dependence-def-23)
5. [Natural total effect](#5-natural-total-effect-def-31-eqs-5-and-6)
6. [Counterfactual Shapley value](#6-counterfactual-shapley-value-def-32-eq-7)
7. [Extended L3 Shapley value](#7-extended-l3-shapley-value-def-a16)
8. [Shapley axioms](#8-shapley-axioms-cor-a18)
9. [Comparison quantities: L1/L2 SVs and PN](#9-comparison-quantities-l1l2-svs-and-pn)
10. [Bounding algorithm](#10-bounding-algorithm-alg-1)
11. [Neural network adaptation](#11-neural-network-adaptation-cf_shapleypy)
12. [Unit tests](#12-unit-tests)
13. [Notes on the paper's numbers](#13-notes-on-the-papers-numbers)

---

## 1. Files

| File | What it contains | Paper anchor |
|---|---|---|
| `shapley.py` | The Shapley aggregation step only: weights, exact coalition enumeration, Eq. 7 over orderings, the moments of the marginal, and Monte Carlo sampling of coalitions (Owen's multilinear form) | Def. 3.2 / Eq. 7, App. B.3, Def. A.16 |
| `scm.py` | An explicit SCM, why-queries, abduction, NTE, L3 SV, extended L3 SV, functional dependence, L1/L2 SVs, PN, and Alg. 1 over a finite model family | Secs. 2–4, App. A–B |
| `paper_examples.py` | The paper's example SCMs, transcribed | Fig. 1, Ex. 2.1/App. A.9, A.10–A.13, B.1–B.7 |
| `cf_shapley.py` | The network adaptation: heads and MLPs of a TransformerLens model as explanatory variables. `compute` enumerates all 2^n coalitions; `compute_monte_carlo` estimates φ by sampling coalitions with Owen's multilinear form, independently for each component (pseudocode.md section 8) | Def. 3.1–3.2 applied to a known SCM; App. F |
| `tests/` | `test_shapley.py`, `test_paper_examples.py`, `test_transformer.py`, `test_qkv_players.py` | Sec. 12 below |

The SCM code (`scm.py`) is the reference implementation. The network code (`cf_shapley.py`) computes the same quantity, with the SCM given by a forward pass. Both build a vector of coalition values `v(Z)` and hand it to `shapley.py`, so the Shapley step is written and tested once.

The public network API is unchanged: `cf_shapley.compute(...)` and `cf_shapley.get_players(...)`, with the same return keys. One key is new: `delta_var` (Sec. 7). `benchmarks/interpbench/run_cf_shapley.py` and the `main16` scripts therefore run without changes. Case 13 rerun through the new code reproduces the stored `main16` results: the largest difference in ϕ is 3×10⁻¹⁰, and v(all) = 49.56 in both.

Run the tests from the repo root:

```bash
/Users/alina/miniconda3/envs/interpbench/bin/python -m pytest methods/cf_shapley/tests -q    # 63 passed
```

---

## 2. The setting: SCMs, units, potential outcomes

> "A structural causal model (SCM) [1, 10] M := ⟨V, U, F, P(u)⟩ contains endogenous variables V, exogenous variables U, functions F where each Vi ← fVi(pa(Vi), UVi) with parents pa(Vi) ⊆ V and noise UVi ⊆ U, and probability measure P(u)." (Preliminaries, p. 2)

> "A unit U = u is a specific realization of the exogenous variables. Potential outcome Yx(u) denotes the value of Y under intervention X = x for unit u, computed as the solution for Y in submodel Mx where all equations for X are replaced by X = x." (p. 3)

**Code: `scm.SCM`.**
- `exogenous` holds P(u) as independent factors. A factor is `{value: prob}` (discrete) or `rng -> value` (continuous). A factor keyed by a tuple of names is a joint distribution, which models the bidirected (confounded) edges of the paper's diagrams.
- `equations` holds F, evaluated in insertion order, so the SCM is recursive.
- `SCM.solve(u, do)` builds the submodel M_x. Every intervened variable's equation is replaced by its constant, and all variables are then solved for unit u. `SCM.potential_outcome(Y, u, do)` returns Y_x(u).
- `enumerate_units()` lists Dom(U) with P(u) for discrete models. `sample_units(n, rng)` draws u ~ P(U) for Monte Carlo.

---

## 3. Why-queries and abduction

> "Definition 2.2 (Explanatory Variable Attribution). An explanatory variable attribution (EVA) is a function ϕ : Ω × W × X → R, where Ω is the space of SCMs over V and W is the space of why-queries Why(Y | e; X) asking why Y = y ∈ e, given evidence E = e, in terms of variables X ⊆ V \ {Y}." (p. 4)

> "Definition A.8 (Extended Why Query). [...] an extended why-query is specified by an event explanandum Y = y (the fact to be explained), explanatory variables X ⊆ V \ {Y}, and evidence E = e where E ⊆ V and {Y} ⊆ E." (p. 19)

**Code: `scm.WhyQuery(outcome, evidence, explanatory)`.** The constructor enforces both constraints: `{Y} ⊆ E` and `Y ∉ X`.

> "The evidence e determines the posterior distribution over exogenous variables P(U|e), identifying which units are consistent with what we observed." (App. A.4, p. 19)

> "the abduction weights P(u|e) = P(u)/ Σ_{u'':V(u'')=v} P(u'') are constant across the NTE basis space." (App. A.8, p. 22)

**Code: `scm.posterior(scm, evidence)`.** It enumerates the units, keeps those with V(u) consistent with e, and renormalizes. This is the abduction-weight formula above. For Alice's case it returns the 4 consistent units out of 2048 (Sec. 12, `test_startup_unit_count`).

---

## 4. Functional dependence (Def. 2.3)

> "Definition 2.3 (Functional Dependence). Consider causal world (M, u) and baseline b = (x′, z′), for Z ⊆ X \ {X}, x′ ∈ Dom(X), and z′ ∈ Dom(Z). The functional dependence of Y on X is cM(b) = Yz′(u) − Yz′,x′(u). (4)" (p. 4)

**Code: `scm.functional_dependence(scm, Y, X, u, x_prime, z_prime)`.** It returns `Y_{z'}(u) − Y_{z',x'}(u)`.

The L3 SV never calls this function. The paper states its desiderata in terms of c, so the tests use it to check those desiderata and Lemma A.9 against the SCM directly.

---

## 5. Natural total effect (Def. 3.1, Eqs. 5 and 6)

> "Definition 3.1 (Natural Total Effect). Given SCM M, why-query w = Why(y|e), and variable subset Z ⊆ X, the natural total effect (NTE) is defined for actual and baseline units u, u′ ∈ Dom(U) as:
> NTE(Z, Y|u′ → u) = Y_{Z(u)}(u) − Y_{Z(u′)}(u)   (5)
> where Z(u) denotes the value of Z in unit u. Here Y_{Z(u)}(u) denotes the outcome in unit u when Z is set to its value in u, and Y_{Z(u′)}(u) denotes the outcome in unit u when Z is set to its value in the baseline unit u′." (p. 6)

**Code: `scm.nte_unit(scm, Z, Y, u_prime, u)`.** It solves u and u′ factually to read Z(u) and Z(u′), then evaluates Y in unit u under `do(Z = Z(u))` and under `do(Z = Z(u′))`. The first term is computed literally, even though consistency makes it equal to Y(u). Variables outside Z are not held fixed: they are recomputed inside unit u. This is what makes the NTE a *total* effect. In the paper's words, "the counterfactual Y_{x′} captures all causal pathways from X to Y" (App. A.5, p. 19).

> "Since the actual unit u is unobserved, we condition on the observed evidence e it induced [...]. When M is known, the conditional expectation below may be estimated via Monte Carlo sampling:
> NTE(Z, Y|e) = E_{u∼P(U|e), u′∼P(U)} [NTE(Z, Y|u′ → u)]   (6)" (p. 6)

**Code: `scm.nte(scm, Z, query, units=None, baselines=None)`.** By default it computes the exact double sum over `posterior(...)` (u ~ P(U|e)) and `enumerate_units()` (u′ ~ P(U), drawn independently of u). Both distributions can be overridden:
- with samples, for the Monte Carlo estimate the quote allows (used for the Gaussian version of Ex. A.13);
- with point masses, which give the fixed-(u, u′) quantities of App. B.3, Tables 5 and 6.

> "Third, natural baseline selection Z(u′) uses the exogenous distribution u′ ∼ P(U) to incorporate causal normality (D4) and reflect the intuition that causes that 'could easily have been otherwise' [30] are more salient explanations." (p. 6)

> "[...] we introduce a distribution PB over baselines b = (x′, z′), induced by u′ ∼ P(U) [...]" (Sec. 2.1, p. 4)

**Code: `scm._baseline_groups`.** `Y_{Z(u′)}(u)` depends on u′ only through `Z(u′)`, which is part of `X(u′)`. `coalition_values` therefore first collapses P(U) into the induced distribution of `X(u′)`, which is the paper's P_B. It then evaluates each distinct baseline once. This regroups the terms of Eq. 6 exactly and is not an approximation. For the startup SCM it reduces 2048 baselines to at most 128.

---

## 6. Counterfactual Shapley value (Def. 3.2, Eq. 7)

> "Definition 3.2 (Counterfactual Shapley Value). Given SCM M, why-query w = Why(y|e) and variable X ∈ X, the counterfactual Shapley value (L3 SV) is the Shapley value of the value function v(Z) = NTE(Z, Y|e):
> ϕ^{L3}_X(M, w) = E_{π∼Unif(Π_X)} [v(π≤X) − v(π<X)]   (7)
> where π is a uniformly random permutation of variables X, Π_X denotes the set of all permutations of X, π≤X denotes variables up to and including X in permutation π, and π<X = π≤X \ {X} is the set of variables preceding X." (p. 6)

**Code, in two parts.**

1. **Value function.** `scm.coalition_values(scm, query)` returns `v[m] = NTE(Z_m, Y | e)` for all 2^|X| coalitions. Coalitions are bitmasks: bit i set means `X[i] ∈ Z`. It also returns the per-(u, X(u′)) rows and their weights P(u|e)·P_B(x′), which Sec. 7 needs.
2. **Shapley step.** `shapley.shapley_values(v)` computes `v @ W` with `W = shapley_weight_matrix(n)`.

The weight matrix is Eq. 7 rewritten as a sum over coalitions, which the paper states explicitly:

> "The permutation-based Shapley formula is equivalent to enumerating all coalitions Z ⊆ X \ {X1} with Shapley weights w(|Z|) = |Z|!(n−|Z|−1)!/n! where n = |X|." (App. B.3, p. 31)

Collecting the coefficient of each `v(Z)` in `Σ_S w(|S|)(v(S∪{i}) − v(S))` gives:
- `W[Z, i] = +w(|Z|−1)` if `i ∈ Z`;
- `W[Z, i] = −w(|Z|)` if `i ∉ Z`.

`shapley.shapley_by_permutations(value_fn, players, permutations=None)` is Eq. 7 read literally, as an average over orderings: all n! orderings by default, or a sample of them. The tests use it as an independent check on `W`. It also gives the Monte Carlo estimator the paper uses at scale:

> "The L3 SV ϕ^{L3}_{Xi}(w; θ) is computed via Monte Carlo estimation over permutations and unit samples as defined in Def. 3.2." (App. C.2.3, p. 38)

**Entry point: `scm.counterfactual_shapley(scm, query, units=None, baselines=None)`.** It returns a `ShapleyResult` with fields `phi` (Eq. 7), `var` (Sec. 7) and `v` (the value function). Each value of `phi` is Eq. 7 applied to `v̄`, the value function averaged over the (u, u′) pairs. Because the Shapley step is linear, this equals the average of the fixed-pair values, which is how App. B.3 describes the computation:

> "To obtain the final attribution ϕ^{L3}_{X1}(w), we average over all possible (u, u′) pairs as specified in Def. 3.2: ϕ^{L3}_{X1}(w) = E_{u′∼P(U), u∼P(U|v)} [ϕ^{L3}_{X1}(w|u, u′)]." (p. 31)

`test_b3_final_value_is_average_of_fixed_pair_values` checks that the two routes agree.

---

## 7. Extended L3 Shapley value (Def. A.16)

> "Definition A.16 (Extended L3 Shapley Value). Given SCM M, why-query w, and variable X ∈ X, the extended L3 Shapley value is the pair Φ^{L3}_X(w) = (E[∆X], Var[∆X]) (28) where ∆X = f(π≤X) − f(π<X) is the marginal NTE contribution under π ∼ Unif(Π_X), u ∼ P(U|e), u′ ∼ P(U). We say Φ^{L3}_X = 0 iff both components vanish." (p. 23)

**Code: `shapley.marginal_moments(v)`.** For each per-pair value vector, it returns E_π[∆] and E_π[∆²]. `counterfactual_shapley` averages both with weights P(u|e)·P(u′) and sets `var = E[∆²] − E[∆]²`. `ShapleyResult.extended(X)` returns the pair `(E[∆X], Var[∆X])`. The network code returns the same variance as `delta_var`.

The variance is what removes the measure-zero exception to D2 (power):

> "If E[∆X] = 0 (the cancellation case), then Var[∆X] > 0 since unit-level marginals are not identically zero, so Φ^{L3}_X ≠ 0." (Thm. A.17 proof, p. 23)

`test_ex_a13_cancellation_and_extended_value` checks this.

---

## 8. Shapley axioms (Cor. A.18)

> "Corollary A.18 (L3 Shapley axioms). L3 SVs satisfy Shapley axioms for value function f(Z) = NTE(Z, Y|e): (1) Null player: If f(S ∪ {X}) = f(S) ∀S ⊆ X \ {X}, then ϕ^{L3}_X(w) = 0 (2) Efficiency: Σ_{X∈X} ϕ^{L3}_X(w) = f(X) − f(∅) (3) Symmetry: [...] (4) Marginality: [...]" (p. 24)

These follow from `W`:
- **Efficiency.** Each row of `W` sums to −1 for ∅, +1 for the full set, and 0 otherwise.
- **Null player.** If every marginal is zero, then ϕ is zero.

The tests check all four axioms on random games and on the paper's examples. The network code also asserts efficiency at runtime. Since NTE(∅) = 0 by consistency, efficiency means Σϕ = v(X).

---

## 9. Comparison quantities: L1/L2 SVs and PN

The paper's counterexamples compare L3 SVs with the following quantities. The code implements them only so that the tests can reproduce those comparisons.

> "L1 SVs (SHAP) [6] operate at Layer 1 (association), using observational conditioning: f^{L1}(Z) = E[Y|z] (36)" and "L2 SVs (do-SHAP) [20, 19, 21] operate at Layer 2 (intervention), using interventional distributions: f^{L2}(Z) = E[Y|do(z)] (37)" (App. B.2.1, p. 29)

**Code: `scm.observational_shapley` and `scm.interventional_shapley`.** Both use the same Shapley step. Here z is the observed value of Z taken from the evidence, following the proof of Prop. A.19, where both value functions are "evaluated at observed values z".

> "PN(x, y|ex) = P(Y_{x′} ≠ y|ex, X = x, Y = y) (Probability of Necessity) (40)" (App. B.2.3, p. 30)

**Code: `scm.probability_of_necessity(scm, query, X, x_prime)`.** It returns P(Y_{x′} ≠ y | e) under the query's evidence.

> "Proposition A.19 [...] Assume (i) fY depends on X only (no exogenous noise UY), (ii) no causation among explanatory variables (Xi ̸→ Xj for all i ≠ j), and (iii) no confounding among explanatory variables (U_{Xi} ⊥⊥ U_{Xj} for i ≠ j). [...] (a) Under (i)–(ii), ϕ^{L2}_X = ϕ^{L3}_X for all X ∈ X. (b) Under (i)–(iii), ϕ^{L1}_X = ϕ^{L2}_X = ϕ^{L3}_X for all X ∈ X." (p. 24)

The tests check this coincidence. They also check that it fails when assumption (iii) is violated.

---

## 10. Bounding algorithm (Alg. 1)

> "Algorithm 1 Bounding L3 Shapley Values (Def. 3.2) 1: Input: Dataset T, causal diagram G, why-query w, variable X 2: Output: Bounds [ϕ−, ϕ+] where ϕ± = ϕ^{L3}_X(M̂±, w) 3: M̂− ← arg min_{Mθ∈Ω̂(T,G)} ϕ^{L3}_X(Mθ, w) 4: M̂+ ← arg max_{Mθ∈Ω̂(T,G)} ϕ^{L3}_X(Mθ, w) 5: Return [ϕ^{L3}_X(M̂−, w), ϕ^{L3}_X(M̂+, w)]" (p. 7)

**Code: `scm.bound_counterfactual_shapley(candidates, query, X)`.** Ω̂ is given as a finite list of SCMs that the caller asserts fit the data and the diagram. Candidates under which the evidence has probability zero are dropped. This mirrors the paper's Color MNIST procedure: "Given evidence (x, y, ŷ), we retain only candidates satisfying fY(x) = y [...] We compute ϕ^{L3}_X for each consistent candidate and report the range [min, max] as the bounds." (App. C.3.3, p. 40)

**Not implemented.** The paper's main route searches a continuous neural-causal-model family by minimizing `L±(θ; T) = −Σ log P^{Mθ}(v_s) ∓ λ ϕ̂^{L3}_X(Mθ, w)` (Eq. 8). That optimization is not implemented here. For the network use case it is not needed: the network *is* the SCM, so every component is observable and intervenable, and ϕ is the paper's oracle value rather than a bound.

---

## 11. Neural network adaptation (`cf_shapley.py`)

The paper has no transformer example. This section separates what the paper states from what this code chooses. **[Paper]** marks a direct reading of a definition. **[Adaptation]** marks a choice made here.

| Paper object | Network object | Status |
|---|---|---|
| Unit u | Clean input x | [Adaptation] |
| Baseline u′ ~ P(U), independent of u (Eq. 6) | Corrupted input x′, drawn independently from the task's input distribution. Pairs (x_i, x′_i) are i.i.d. draws of (u, u′). | [Adaptation] of Eq. 6 |
| Endogenous V | The output of every component: `blocks.L.attn.hook_result[:, :, h]` and `blocks.L.hook_mlp_out` | [Adaptation] |
| Explanatory variables X ⊆ V \ {Y} | All heads and MLPs (`get_players`); or each head's query, key and value (`blocks.L.attn.hook_q/k/v[:, :, h]`) and the MLPs (`get_qkv_players`, passed as `players=`). The embedding is excluded | Def. 2.2 lets the analyst choose X ("which prescribe the subset of variables to attribute to", p. 4) |
| Abduction P(U \| e) | Point mass at x: the forward pass is deterministic | [Paper] App. B.3: "when u uniquely determines v (e.g., fully deterministic SCMs), P(U\|v) concentrates on a single u" |
| Y_{Z(u′)}(u) | Run on x. Each component in Z outputs its value on x′, and every other component recomputes from the patched residual stream (`CoalitionPatcher`). | [Paper] Eq. 5, read literally |
| Outcome Y | The network output: Y_{Z(u)}(u) = f(x), Y_{Z(u′)}(u) = f_{Z(x′)}(x). Default NTE (single-value outputs) = f(x) − f_{Z(x′)}(x) on output 0, signed, averaged over non-BOS positions (`output_difference`). Classification: no default; the caller passes an `nte_fn` (IOI: logit difference). `kl_divergence` is an explicit option, used by the InterpBench and TracrBench classification runners. | Single-value: [Paper] Eq. 5. Classification: the task's numeric readout, then Eq. 5 |
| ϕ | `compute` returns Eq. 7 on v̄, the value function averaged over pairs (Eq. 6). Per-pair Shapley values are kept for a bootstrap over pairs. | [Paper] Eqs. 6–7 |
| Var[∆X] | `delta_var` | [Paper] Def. A.16 |

**Structure.**
- `CoalitionPatcher` caches Z(u′) with one forward pass on x′. Its `run(mask)` method evaluates `Y_{Z(u′)}(u)` for any coalition bitmask.
- `coalition_values` fills `V[pair, mask]` = Eq. 5.
- `compute` multiplies by the shared `W` from `shapley.py` and averages.

**Runtime checks.**
1. *Consistency.* The empty coalition reproduces the clean output, so `NTE(∅) = 0`. This is `Y_{Z(u)}(u) = Y(u)`, which the paper uses in D.2: "By counterfactual consistency [1] (setting variables to their actual values yields the factual outcome)".
2. *SCM mapping.* Setting every player and the embeddings to their x′ values reproduces `model(x′)`. In SCM terms, setting all of V to V(u′) gives Y(u′). This confirms that the players together with the embeddings account for all of the network's computation.
3. *Efficiency* (Cor. A.18): Σϕ = v(X).

**What the paper's guarantees mean here.**
- D1 holds exactly. A component whose output never changes between x and x′ is a null player, and `test_d1_dead_components_get_zero` checks this.
- D2 is guaranteed only off a measure-zero set of parameters, and it needs analyticity (Lem. A.15: "If ϕ^{L3}_X(θ) [...] is an analytic function of θ that is not identically zero"). ReLU networks are not analytic, and trained weights are one specific point. The code reports `delta_var` so that an exact cancellation (E[∆] = 0 with Var[∆] > 0) can be detected.

---

## 12. Unit tests

63 tests in three files. All pass in about 5 s.

### 12.1 `tests/test_paper_examples.py`: examples drawn from the paper

Printed values are checked to the precision the paper prints them: ±0.005 for two decimals, ±0.0005 for three. Values the paper does not print but which follow from its definitions are labelled *derived* and checked exactly.

**Fig. 1, Thm. 2.5 and Alg. 1: why L3 information is needed**

| Test | Paper source | What it checks |
|---|---|---|
| `test_fig1_identical_L1_L2_distributions` | Fig. 1: "Two scenarios with identical observational and interventional distributions" | P(V_z) is identical in the betting game and the coin flips, for every Z ⊆ V and every z. This is the P_{L1:2}(M) of Thm. 2.5. |
| `test_fig1_L3_separates_betting_game_from_coin_flips` | Ex. 1.1 ("the but-for test identifies her bet as a cause of her win") and Ex. 1.2 ("Alice's coin flip is not a cause of Bob's") | ϕ_X = 0.5 in the betting game and 0 in the coin flips. Derived: abduction gives U_Y = 0, and P(X′ = 0) = 0.5. |
| `test_thm_2_5_L1_L2_shapley_cannot_separate_fig1` | Thm. 2.5 proof sketch: "Any L1:2-only EVA must assign the same value in both"; footnote 2: SHAP gives zero "because X ⊥ Y" | L1 and L2 SVs are equal across the two models, and both are 0. |
| `test_alg1_bounds_over_fig1_models` | Alg. 1 / Thm. 4.2 (validity and tightness) | With Ω̂ = {betting, coin}, the bounds are [0, 0.5]. They contain each model's value and are attained by those models. |
| `test_eq16_nte_is_probability_weighted_pn` | Eqs. 11–16 and 43: "NTE(X, Y\|x, y) = P(x′)PN(x, y\|x, y)" | Checked on the betting game and on both variables of the forest fire. |

**Ex. 2.1 (Alice's startup): functional dependence and the oracle values**

| Test | Paper source | What it checks |
|---|---|---|
| `test_startup_functional_dependence_but_for_values` | Sec. 2.1 (2): "c(X1=0, ∅) = 10 − 1 = 9", "c(X4=0, ∅) = 8 and c(X5:7=0, ∅) = 1" | `functional_dependence` gives exactly these values. For X1 the unit has U_j^1 = 0, as the paper specifies. |
| `test_startup_non_causes_have_zero_functional_dependence` | Sec. 2.1 (1): "c(x3′, z′) = 0 for all baselines"; for X2, "by abduction [...] c(x2′, z′) = 0 for all baselines" | Abduction yields U3 = 1 and U_j^2 = U_j^3 = 1. c = 0 for X2 and X3, for all 2^6 Z and every z′. |
| `test_startup_unit_count` | App. B.3: "2^11 = 2048 possible u settings, of which 4 are consistent with the observed v" | 2048 units in total; 4 in the posterior. |
| `test_sec3_single_variable_nte_grant_vs_background_check` | Sec. 3: "The expected NTE for X6 is therefore 0.95 [...] X7 yields an expected NTE of only 0.05 [...] The gap of 0.90" | NTE({X6}) = 0.95, NTE({X7}) = 0.05, gap 0.90. |
| `test_table2_oracle_values` | Table 2 and Table 3 "L3 SV (ours)": 4.06, 0.00, 0.00, 4.29, 0.54, 0.93, 0.03 | The exact L3 SVs match all seven printed values. Computed: 4.061, 0, 0, 4.286, 0.536, 0.926, 0.026. |
| `test_startup_desiderata` | Table 1 "Expected" row; Thm. 3.3 | D1: ϕ2 = ϕ3 = 0. D2: ϕ1 and ϕ4..7 are nonzero. D3: ϕ4 > ϕ5. D4: ϕ6 > ϕ7. |
| `test_ex_b7_effect_scaling_ratio_in_startup` | App. B.4.6: "ϕ4 = 4.29 and ϕ5 = 0.54, with ϕ4/ϕ5 ≈ 7.9 ≈ 8" | The exact ratio is 8. The ratio of the rounded values is 7.9 (see Sec. 13). |
| `test_startup_efficiency` | Cor. A.18 (efficiency) | Σϕ = v(X) − v(∅) = NTE(X, Y\|e) = 9.836, with v(∅) = 0. |

**App. B.3, Tables 5 and 6: the computation for one fixed (u, u′) pair**

| Test | Paper source | What it checks |
|---|---|---|
| `test_table5_fixed_pair_value_for_x1` | Table 5, with "u′ = (0, ..., 0) (all-zeros baseline) and u [...] with U_4^1 = U_5^1 = 0" | ϕ_X1(w\|u, u′) = 4.50. |
| `test_table5_rows` (8 cases) | Rows ∅, {X4}, {X5}, {X6}, {X4,X5}, {X5,X6}, {X4,X5,X6}, {X2,X3,X5,X6,X7} of Table 5 | The columns Y_{Z∪{X1}}(u′) and Y_Z(u′) (the outcome in u with the coalition at its u′ values) and NTE = 10 − that value. |
| `test_table6_fixed_pair_value_for_x2` | Table 6: every marginal for X2 is 0 | ϕ_X2(w\|u, u′) = 0.00. |
| `test_b3_final_value_is_average_of_fixed_pair_values` | App. B.3: "ϕ^{L3}_{X1}(w) = E_{u′∼P(U), u∼P(U\|v)}[ϕ^{L3}_{X1}(w\|u, u′)]" | Averaging the fixed-pair values over the 4 units and P(U) recovers ϕ1 = 4.06. |

**Lemma A.9**

| Test | Paper source | What it checks |
|---|---|---|
| `test_lemma_a9_marginal_nte_equals_functional_dependence` (X1, X4, X6) | Eq. 17: "c(M, u, X, Y, b) = NTE(Z ∪ {X}, Y\|u′ → u) − NTE(Z, Y\|u′ → u)" | Exact equality on the startup SCM, for every consistent u, 40 random u′, and all 64 coalitions Z ⊆ X \ {X}. |

**App. A.7: normality**

| Test | Paper source | What it checks |
|---|---|---|
| `test_ex_a10_forest_fire_lightning_over_oxygen` | Ex. A.10: "human intuition identifies lightning as the cause of the forest fire, not oxygen" | ϕ_lightning > ϕ_oxygen > 0. |
| `test_ex_a11_team_selection_experience_over_fitness` | Ex. A.11: "Bob's amateur experience is the better explanation" | ϕ_experience > ϕ_fitness > 0. |
| `test_ex_a12_guessing_game_values` | Ex. A.12, Eqs. 21–23: "ϕ_Alice = 0.039, ϕ_Bob = 0.515, ϕ_Carol = 0.429" and "L3 SVs correctly rank Bob > Carol > Alice" | All three values (computed: 0.0388, 0.5148, 0.4293) and the ranking. |

**Ex. A.13, Def. A.16 and Thm. A.17: cancellation and the extended L3 SV**

| Test | Paper source | What it checks |
|---|---|---|
| `test_ex_a13_closed_form` (3 parameter settings) | Eq. 27: "ϕ^{L3}_{X1} = (2α + βγ)/2 x1" | Exact, using zero-mean discrete noise {−1, +1} so that P(U) can be enumerated. Eq. 27 depends on the noise only through its zero mean. |
| `test_ex_a13_monte_carlo_gaussian` | Eq. 6: "may be estimated via Monte Carlo sampling" | Gaussian noise with 4000 sampled baselines; matches Eq. 27 within ±0.1. |
| `test_ex_a13_cancellation_and_extended_value` | Ex. A.13: "When α = −βγ/2, we have ϕ_{X1} = 0 despite X1 having both nonzero total effect (α + βγ) and direct effect α"; Thm. A.17 | E[∆] = 0 while Var[∆] > 0. |
| `test_def_a16_variance_zero_for_non_causes` | Thm. A.17 proof: Φ = 0 "iff all unit-level marginal NTE contributions vanish pointwise" | In the startup SCM, (E, Var) = (0, 0) for X2 and X3, and Var > 0 for every cause. |

**Prop. A.19: when L1, L2 and L3 SVs coincide**

| Test | Paper source | What it checks |
|---|---|---|
| `test_prop_a19_coincide_under_conditions` | Prop. A.19(b), on Ex. B.7 (Y = 8X4 + X5, independent X4, X5), which satisfies (i)–(iii) | L1 = L2 = L3 = (0.4, 0.05). Derived: coefficient × P(X′ = 0). |
| `test_prop_a19_confounding_breaks_L1_equals_L2` | Prop. A.19 needs (iii); Ex. B.2 violates it | L1 = 0.5, while L2 = L3 = 0. |

**App. B.1 and B.4: counterexamples to prior methods**

| Test | Paper source | What it checks |
|---|---|---|
| `test_b1_chain_and_fork` | Eqs. 33–34: chain, "X causes Y"; fork, "X does not cause Y" | ϕ_X > 0 in the chain; ϕ_X = 0 in the fork. |
| `test_ex_b2_spurious` | Ex. B.2: "ϕ^{L1}_{X1} = 0.5 [...] L2 and L3 SVs both correctly assign ϕ^{L2}_{X1} = ϕ^{L3}_{X1} = 0" | L1 = 0.5, L2 = 0, L3 = 0. |
| `test_ex_b3_negative_chain` | Ex. B.3: in Alice's unit (U2 = 1), "changing X1 from 1 to 0 would not change Y", so D1 requires ϕ_X1 = 0; L1 and L2 are nonzero | L3 = 0 at the fixed unit; L1 = L2 = 0.25 (see Sec. 13). |
| `test_ex_b4_positive_chain_fixed_baseline_artifact` | Ex. B.4: "If baseline u′ = (U1 = 1, U2 = 0) (same as actual unit) [...] ϕ^{CF}_{X1} = 0"; "If baseline u′ = (U1 = 0, U2 = 0) [...] ϕ^{CF}_{X1} > 0" | The fixed baseline u′ = u gives 0. The baseline (0, 0) gives 1. The probability-weighted L3 SV is 0.5 (derived), and L2 > 0. |
| `test_ex_b5_overdetermination` | Ex. B.5, Eqs. 52–54: "PN(X4, Y \| x, y) = 0 despite X4 being a cause of Y"; "L3 SVs correctly assign ϕ4 ≠ 0 and ϕ5 ≠ 0" | PN = 0. ϕ4 = ϕ5 = 0.00125 (derived: 0.05²/2). |
| `test_ex_b6_conjunctive` | Ex. B.6: the all-zeros baseline gives "ϕ^{CF}_{X6} = ϕ^{CF}_{X7} = 0.5", which violates D4; "L3 SVs assign ϕ6 = 0.93 and ϕ7 = 0.03" | The fixed baseline gives 0.5 and 0.5. Probability-weighted: ϕ6 = 0.92625, ϕ7 = 0.02625 (derived), which round to the paper's 0.93 and 0.03. |
| `test_ex_b7_scaled_pn_is_binary` | Ex. B.7, Eqs. 57–58: "PN(X4) = PN(X5) = 1" despite the eightfold difference | PN = 1 for both, while ϕ4 = 8ϕ5. |

### 12.2 `tests/test_shapley.py`: the Shapley step (Def. 3.2, Cor. A.18)

| Test | What it checks |
|---|---|
| `test_weight_matrix_equals_eq7_over_all_orderings` (n = 1..5) | `v @ W` equals Eq. 7 averaged over all n! orderings, on random games. |
| `test_weights_sum_to_one_per_player` | The weights w(\|S\|) form a probability distribution over π<i (App. B.3). |
| `test_efficiency_row_sums` | The row sums of W are −1, 0, …, 0, +1, so Σϕ = v(X) − v(∅) for any v. |
| `test_null_player_and_symmetry` | Cor. A.18 (1) and (3). |
| `test_marginality` | Cor. A.18 (4): adding a constant to v leaves ϕ unchanged. |
| `test_marginal_moments` | E[∆] = ϕ, and E[∆²] matches enumeration over orderings. These are the two ingredients of Def. A.16. |
| `test_sampled_permutations_converge` | Sampled orderings (App. C.2.3, C.3.2) converge to the exact ϕ, and efficiency holds exactly for every draw. |
| `test_coalition_distribution_is_shapley_weight` | Drawing q ~ Unif[0,1] and then each other player with probability q gives P(S) = w(\|S\|). |
| `test_sampled_unbiased` | The mean sampled marginal converges to the exact ϕ within 4 SE on a random game. |
| `test_sampled_second_moment` | The mean squared sampled marginal converges to E[∆²] (Def. A.16). |

### 12.3 `tests/test_transformer.py`: the network adaptation

The paper has no network example, so these tests check that `cf_shapley.py` computes the paper's quantity. They use tiny random HookedTransformers: 2 layers, 2 heads, 6 players, 64 coalitions.

| Test | What it checks |
|---|---|
| `test_players` | Player labels and order: L0H0, L0H1, MLP0, L1H0, L1H1, MLP1. |
| `test_empty_coalition_and_nonnegative` | NTE(∅) = 0 (consistency), and every classification NTE ≥ 0 because it is a KL divergence. |
| `test_eq5_matches_independent_patching` | Coalition values equal a separately written resample-patching implementation of Eq. 5. |
| `test_eq7_by_orderings_matches_compute` | The per-pair ϕ equals Eq. 7 evaluated literally over all 720 orderings. |
| `test_efficiency_per_pair_and_overall` | Σϕ = v(X) for the averaged game and for each pair; `delta_var` is finite and ≥ 0. |
| `test_d1_dead_components_get_zero` | D1 / null player: a head with W_O = 0 and an MLP with W_out = 0 get ϕ = 0 and Var[∆] = 0, while live components get nonzero credit. |
| `test_regression_output` | Regression models (d_vocab_out = 1, signed NTE) also satisfy efficiency. |
| `test_regression_nte_is_signed_eq5_difference` | Regression NTE is f(x) − f_{Z(x′)}(x), checked against independent hooks for the full coalition, and takes both signs. |
| `test_row_masks_match_global_masks` | `RowPatcher` (a different coalition in each batch row) gives the same values as `coalition_values`. |
| `test_monte_carlo_matches_exact` | `compute_monte_carlo` agrees with exact `compute` within 4 `se_mc` on the same pairs, and `v_all` matches. |
| `test_monte_carlo_dead_components_get_zero` | Null player: dead components get ϕ = 0 and Var[∆] = 0 exactly. |
| `test_monte_carlo_regression_output` | Regression models run and return marginals of the expected shape. |

---

## 13. Notes on the paper's numbers

Reproducing the examples exactly turned up three places where a printed number needs context. None of them affects the definitions.

1. **ϕ4/ϕ5 "≈ 7.9" (App. B.4.6).** The exact ratio in the startup SCM is 8.000. X4 and X5 share one pitch mechanism and enter Y with coefficients 8 and 1. The 7.9 is 4.29/0.54, computed from the rounded table values. The test checks both readings.
2. **Ex. B.3, "ϕ^{L1}_{X1} = 1 − 0.5 = 0.5".** This is the contrast E[Y\|X1=1] − E[Y\|X1=0]. The Shapley value with X = {X1} uses v(∅) = E[Y] = 0.75 and is 1 − 0.75 = 0.25. (Ex. B.2, by contrast, uses E[Y\|X1=1] − E[Y].) The paper's point, that L1 and L2 are nonzero where D1 requires zero, holds for both numbers. The test checks 0.25.
3. **Table 3 "L3 SV (min)/(max)" rows.** These come from the NCM optimization (Eq. 8, App. C.2), which is not implemented here (Sec. 10), so they are not tested. The oracle row is tested.
