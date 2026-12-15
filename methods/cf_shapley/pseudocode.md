# Counterfactual Shapley values (CF Shapley) on InterpBench-style transformers

> **Note (2026-11-19):** `cf_shapley.py` was rewritten on top of `shapley.py` and the paper reference implementation `scm.py`. See `IMPLEMENTATION.md` for the current paper-to-code mapping and tests. The line numbers cited in sections 3 and 8 below refer to the old file. The node-game computation they describe is unchanged and reproduces the stored case-13 results.

Design document for CF Shapley (`cf_shapley.py` in this directory; the InterpBench runner is `benchmarks/interpbench/run_cf_shapley.py`). The node game (section 3) is implemented and has been run on cases 3 and 13 (results in `benchmarks/interpbench/experiments/pilot_cases_3_13/cf_shapley/node_game_summary.md`) and on the main-16 cases (`benchmarks/interpbench/experiments/main16/`). The edge game (section 4) is designed but not implemented.

Tags used throughout: **[Paper]** means the source states it (with a reference). **[Adaptation]** means it is a design choice made here for neural networks, and the paper does not say it.

Source: Lee, Plečko, Bareinboim, *Improving Causal Explanations*, Technical Report R-135, May 2026 (https://causalai.net/r135.pdf). Page numbers are the printed ones.

**Terminology.** The paper's quantity is the *counterfactual Shapley value* (L3 SV); in this repo the method is called **CF Shapley**. It uses "causal Shapley values" only for the interventional L2 methods of Heskes et al., Janzing et al. and Jung et al. (App. E, p. 51), which it treats as prior work.

---

## 1. The paper's definition: Eqs. 5, 6 and 7

**Setting [Paper].** An SCM is M = ⟨V, U, F, P(u)⟩. A unit is a realization u of the exogenous variables. A why-query Why(Y | e; X) asks why Y = y given evidence e, in terms of explanatory variables X ⊆ V \ {Y} (pp. 3-4, Def. 2.2).

The definition is three nested steps.

**Step 1: one unit, one baseline (Eq. 5, Def. 3.1, p. 6).** For a set Z ⊆ X, actual unit u and baseline unit u':

    NTE(Z, Y | u' → u) = Y_{Z(u)}(u) − Y_{Z(u')}(u)

Y_{Z(u')}(u) is the outcome in unit u when Z is set to the values it takes in unit u'. Variables outside Z keep responding to the intervention inside unit u.

**Step 2: average over units and baselines (Eq. 6, p. 6).**

    v(Z) = NTE(Z, Y | e) = E_{u ~ P(U|e), u' ~ P(U)} [ NTE(Z, Y | u' → u) ]

The baseline u' is drawn from the natural P(U), independently of u. This probability weighting is what gives normality (D4).

**Step 3: Shapley value of v (Eq. 7, Def. 3.2, p. 6).**

    φ_X = E_{π ~ Unif(Π_X)} [ v(π_{≤X}) − v(π_{<X}) ]

π is a uniformly random ordering of all variables in X. π_{<X} is the set of variables before X in π, and π_{≤X} adds X. The graph does not restrict the orderings.

**Why Step 3 is needed [Paper].** v is defined on all 2^|X| subsets, not per variable (p. 6). Each marginal v(S ∪ {X}) − v(S) equals X's functional dependence with S moved to its baseline (Lemma A.9, p. 20), so X has one effect per contingency S. Eq. 7 averages them. A single NTE per variable misses contingencies, e.g. overdetermination (Example B.5, pp. 35-36).

**Guarantees [Paper].** Shapley axioms, including efficiency Σ_X φ_X = v(X) − v(∅) (Cor. A.18, p. 24). D1, D3, D4 hold for all SCMs and D2 except on a measure-zero set of parameters (Thm. 3.3, p. 7). When M is unknown, L3 values are not point-identified (Thm. 2.5) and the paper bounds them (Alg. 1). Here M is known, so this is not needed (2.4).

---

## 2. Mapping the paper's objects to the network

### 2.1 The SCM

| Paper object | Network object | Status |
|---|---|---|
| Exogenous U | The input token sequence x (an integer tensor). The only exogenous variable. | [Adaptation] |
| P(U) | The case's data distribution, realized by the repo generator (`get_clean_data`, `get_corrupted_data`). Task labels are never used. | [Adaptation] |
| Endogenous V | Embedding I, the components C = {`blocks.L.attn.hook_result[h]`, `blocks.L.hook_mlp_out`}, and Y | [Adaptation] |
| Structural functions F | Each component computes from the residual-stream sum of all earlier components. Fixed by the weights. | [Adaptation] |
| Unit u, baseline u' | Clean input x, corrupted input x' | [Adaptation] |
| Y_{Z(u')}(u) | Run on x, with each component in Z given its output on x', all other components recomputed. A resample (interchange) ablation. | Direct reading of Eq. 5 |

### 2.2 Outcome Y and the NTE

Y is the network's output. Y_{Z(u)}(u) = f(x), the output on x with nothing patched, and Y_{Z(u')}(u) = f_{Z(x')}(x), the output on x with the components in Z patched from x'. Eq. 5 is their difference.

- **Regression: Eq. 5 as written.** NTE(Z | x' → x) = f(x) − f_{Z(x')}(x) on output 0, averaged over non-BOS positions. It is signed. With i.i.d. x and x', the averaged φ may sum to about zero, because the total effect f(x) − f_{X(x')}(x) has mean near zero. This is not a reason to change Y: a component whose signed effects cancel still has Var[Δ_X] > 0, and the extended L3 SV (E[Δ_X], Var[Δ_X]) of Def. A.16 reports it (`delta_var`).
- **Classification: no default.** A categorical output must be reduced to a number before Eq. 5's subtraction, and that choice belongs to the task: e.g. IOI uses the logit difference logit(IO) − logit(S) at the last position (`benchmarks/ioi_gpt2_small`). Calling the methods on a categorical model without an `nte_fn` raises an error. `kl_divergence` (KL(softmax f(x) ‖ softmax f_{Z(x')}(x)), ≥ 0, unsigned, not Eq. 5's difference) remains only as an explicit option; the InterpBench and TracrBench classification runners pass it explicitly to keep their earlier behaviour.

### 2.3 Players: the node game

**Players X = the 10 components** (2 layers × 4 heads + 2 MLPs). The embedding I is not a player: it defines the unit and is in every circuit. Patching a component replaces its whole output, so every downstream reader sees the x' value. This is the user's stated granularity (a node is a full head or MLP), and it fits the paper directly, since every player is a variable in V.

Evaluation is at node level: the ground-truth nodes are the components touched by an edge in the HF `edges.pkl`. A node game cannot give edge-level TPR/FPR without extra rules (section 4).

### 2.4 Determinism and identification

- The network is deterministic given x, so abduction is trivial: with the input as evidence, P(U | e) = δ_x (App. B.3, p. 31).
- M is known and every component is observable and intervenable, so φ is computed directly as the paper's oracle value. Alg. 1 and the bounds are not needed.
- All randomness is in the choice of (x, x'). Each NTE is one deterministic forward pass.

### 2.5 SIIT low-level model versus Tracr high-level model

The procedure applies to any network with this component graph.

| Aspect | SIIT LL model (used here) | Tracr HL model |
|---|---|---|
| Source | HuggingFace `ll_model.pth`, `ll_model_cfg.pkl` | Repo `case.get_hl_model()` (raw `HookedTracrTransformer`, not `IITHLModel`) |
| Ground truth | HF `edges.pkl` | `case.get_hl_gt_circuit()` |
| Caveat | Inputs from case classes, never labels | Case 13's repo program was rewritten after the LL weights were trained, so HL-to-LL comparisons for case 13 are invalid |

---

## 3. Node game pseudocode (implemented in `cf_shapley.py`)

### 3.1 Inputs and outputs

    INPUT
      model, edges.pkl          # from HuggingFace
      clean_inputs              # case.get_clean_data(...).get_inputs()
      corrupted_inputs          # case.get_corrupted_data(...).get_inputs()
      pairing                   # "index": (x_i, x'_i); "all": every (x, x') combination
    OUTPUT
      φ_c for each of the 10 components, with 95% bootstrap CI
      node AUROC, and whether the top-k components equal the ground truth

### 3.2 Notation: coalitions as bitmasks, values as a matrix

    n  = number of players (10)              players in order L0H0..L0H3, MLP0, L1H0..L1H3, MLP1
    N  = 2^n = 1,024 coalitions              coalition Z ↔ integer m ∈ {0, …, N−1}, bit i of m set ⇔ player i ∈ Z
    P  = number of (x, x') pairs             1,000 for case 13; 65,536 for case 3
    |m| = number of set bits in m            m = 0 is ∅, m = N−1 is all players

All the work is in three arrays:

| Array | Shape | Entry | Code |
|---|---|---|---|
| V | P × N | V[p, m] = NTE(Z_m \| x'_p → x_p), the Eq. 5 value of coalition m on pair p | `coalition_values`, lines 107-141 |
| W | N × n | Shapley weights (3.4) | `shapley_weight_matrix`, lines 94-104 |
| Φ | P × n | Φ[p, i] = Shapley value of player i on pair p, Φ = V W | line 184 |

### 3.3 Step 1: fill V (Eq. 5)

For a batch of B pairs (rows p … p+B−1 of V):

    COALITION_VALUES(x[1..B], x'[1..B]):                 # lines 107-141
      A'      ← outputs of all n components on x'        # one cached forward pass, B sequences
      o_clean ← model(x)                                 # one forward pass
      V_b[:, 0] ← 0                                      # empty coalition
      for m in 1 .. N−1:
        o ← model(x), where each player i with bit i of m set outputs A'[i]
                       instead of its own value; all other players recompute
        V_b[:, m] ← NTE(o_clean, o)                      # 2.2: o_clean − o (regression), KL (classification)
      assert NTE(o_clean, model(x) with mask 0) ≈ 0
      return V_b                                         # B × N

    Cost: N − 1 = 1,023 patched forward passes per batch.
    Check (lines 113-119): patching every player plus the embeddings reproduces model(x').

### 3.4 Step 3 as a matrix: W (Eq. 7)

Eq. 7 is an expectation over uniform orderings. The set of players before i in a uniform ordering equals S with probability w(|S|) = |S|! (n−|S|−1)! / n!. So Eq. 7 is exactly:

    φ_i = Σ_{S ⊆ X\{i}}  w(|S|) · ( v(S ∪ {i}) − v(S) )

Each coalition value v(Z_m) appears in this sum once for every player i:
- if i ∈ Z_m, as the term v(S ∪ {i}) with |S| = |m| − 1, so with coefficient + w(|m| − 1);
- if i ∉ Z_m, as the term v(S) with S = Z_m, so with coefficient − w(|m|).

Collecting the coefficients gives φ_i = Σ_m W[m, i] · v(Z_m), with

    W[m, i] = + (|m|−1)! (n−|m|)! / n!    if bit i of m is set
              −  |m|! (n−|m|−1)! / n!     otherwise

so for any value vector v (length N), **φ = vᵀ W** (length n). This is exact, with no sampling of orderings. `v @ W` was checked against brute-force enumeration of all orderings on random games.

**Row sums of W give efficiency.** Σ_i W[m, i] = |m| · w(|m|−1) − (n−|m|) · w(|m|), which is +1 for m = N−1 (all players), −1 for m = 0, and 0 for every other m. So Σ_i φ_i = v(all) − v(∅) = v(all) for any v. The assert at line 190 checks this, but since it follows from W alone, it tests the arithmetic, not the patching.

### 3.5 Steps 2 and 3 together: Φ = V W and the average (Eqs. 6, 7)

    W ← SHAPLEY_WEIGHT_MATRIX(n)                         # N × n, line 180
    for each batch b of B pairs:                         # lines 182-186
      V_b ← COALITION_VALUES(x_b, x'_b)                  # B × N
      Φ_b ← V_b W                                        # B × n: Shapley values for each pair;
                                                         # the with-i minus without-i differences happen here (3.4)
      v_sum ← v_sum + 1ᵀ V_b                             # running column sums of V (length N)
    Φ ← stack of Φ_b                                     # P × n, line 187
    v̄ ← v_sum / P                                        # length N: Eq. 6, line 188
    φ ← (1/P) 1ᵀ Φ                                       # length n: mean over pairs, line 189

**Why averaging Φ is Eq. 6 followed by Eq. 7.** Matrix multiplication is linear:

    φ = (1/P) 1ᵀ Φ = (1/P) 1ᵀ (V W) = ((1/P) 1ᵀ V) W = v̄ᵀ W

Averaging the per-pair Shapley values (left) equals applying Eq. 7 to the averaged value function v̄ (right), which is what the paper defines. The code keeps Φ because its rows give the bootstrap: resample P rows with replacement, average, repeat (lines 193-195). Only Φ (P × n) and v_sum (N) are stored, never the full V (P × N).

x plays u and x' plays u' ~ P(U), drawn independently. [Adaptation] The paper conditions u on the evidence of one why-query. Here u is averaged over clean inputs to get one global circuit (6.2). Case 3 uses all 256 × 256 pairs, which is the exact expectation over a uniform P(U). Case 13 samples 1,000 pairs.

### 3.6 How the Shapley values are used

    share_c  ← φ_c / v(all)                 # fraction of the total effect, sums to 1
    score_c  ← | φ_c |                      # line 197
    top_k    ← the k components with the largest score, k = |ground truth|
    AUROC    ← P(score of a random GT component > score of a random other one), ties half

- **Primary readout:** the table of φ_c, CI and share. A circuit is the set of components with a large share. On cases 3 and 13 the gap between the smallest ground-truth share and the largest non-circuit share is about 40× and 770×.
- **Top-k:** does the ranking put exactly the ground-truth components first?
- **AUROC:** threshold-free, used only to compare with ACDC. It equals the area under the ROC from sweeping a threshold τ on score (component in circuit iff score > τ). With 10 components it has little resolution.
- **Absolute value:** a component can have negative φ when corrupting it partly offsets other corruptions. The ground truth has no sign, so ranking uses |φ|. The signed value is kept for analysis.
- **Bootstrap CI:** resamples pairs (line 193). For case 3 with all pairs, φ is exact over P(U) and the CI is not sampling uncertainty.

---

## 4. Edge game (designed, not implemented)

Players are the 53 candidate edges (one sender's contribution to one receiver), which needs an augmented SCM with one variable per edge [Adaptation]. It can score against `edges.pkl` at edge level, which the node game cannot.

The 2^53 ≈ 9 × 10^15 coalitions are too many, so φ would be estimated by Monte Carlo sampling of coalitions, exactly as in section 8 with the 53 edges as players. Each sampled marginal costs 2 patched passes.

**Known limitation.** Positional embeddings are identical on same-length inputs, so a resample-based edge game gives φ ≈ 0 to positional edges such as case 3's `input → L1H2`, an expected false negative. The node game is not affected, since it scores L1H2 as a whole.

---

## 5. Cost (forward passes)

| Computation | Players | Coalitions | Patched passes per pair | Measured |
|---|---|---|---|---|
| Node exact, case 13 (1,000 pairs) | 10 | 1,024 | 1,023 | 34 s |
| Node exact, case 3 (65,536 pairs) | 10 | 1,024 | 1,023 | 303 s |
| Edge exact | 53 | 2^53 | infeasible | n/a |
| Edge Monte Carlo (m samples per edge) | 53 | n/a | 2 · 53 · m + 1 | not run |
| Node Monte Carlo, case 21 (m samples per component) | 20 | n/a | 2 · 20 · m + 1 = 40m + 1 | not run |

For comparison, exact enumeration of case 21 needs 2^20 − 1 ≈ 1.05 × 10^6 patched passes per pair; Monte Carlo with m = 100 needs 4,001.

---

## 6. Open choices and points where the paper does not transfer

| # | Topic | [Paper] states | [Adaptation] chosen here |
|---|---|---|---|
| 6.1 | Outcome Y | Y is a scalar variable; NTE is a difference of outcomes (Eq. 5) | Y is the network output. Regression: the Eq. 5 difference on output 0. Classification: no default; the task supplies a numeric readout (2.2) |
| 6.2 | Local versus global | L3 values are per why-query | Average over clean inputs to get one global circuit. By linearity this is the Shapley value of the averaged v. |
| 6.3 | Baselines | Natural u' ~ P(U), independent of u (Eq. 6). Fixed baselines violate D4. | x' resampled from the case distribution. Mean or zero ablation only as sensitivity checks. |
| 6.4 | Embedding as a player | X is analyst-chosen (Def. 2.2) | Excluded from the node game |
| 6.5 | Direct embedding → output path | Not applicable | Left clean, not a player |
| 6.6 | D2 (power) | Holds except on a measure-zero set, assuming analytic φ | Not relied on: ReLU/GELU networks with trained weights are specific points |
| 6.7 | Sign | Desiderata distinguish zero from nonzero | Rank by abs(φ), keep the signed value |
| 6.8 | Permutation distribution | Uniform over all of X | Kept uniform. Computed exactly for 2-layer node games (n = 10); estimated by Monte Carlo sampling of coalitions when exact enumeration is too costly, e.g. case 21 with n = 20 (section 8). |

---

## 7. Results

From `results/node_game_summary.md`. The top-k components equal the ground truth in both cases, and node AUROC is 1.000, the same as ACDC against the HF ground truth.

| Case | v(all) | Ground-truth φ (share of v(all)) | Largest non-circuit share |
|---|---|---|---|
| 3 (regression, all 65,536 pairs) | 0.2068 | L1H2 0.112 (54%), MLP0 0.097 (47%) | L1H0, 1.2% |
| 13 (classification, 1,000 pairs) | 49.56 | MLP1 20.48 (41%), MLP0 20.15 (41%), L0H1 6.00 (12%), L0H0 2.92 (6%) | below 0.01% |

**Check against a hand derivation (case 3).** If only MLP0 and L1H2 mattered and MLP0 acted only through L1H2, then v(MLP0, L1H2) = v(L1H2), giving φ_MLP0 = v(MLP0)/2 and φ_L1H2 = v(L1H2) − v(MLP0)/2. The measured v(MLP0, L1H2) is 1.6% above v(L1H2), so the prediction holds only roughly: 0.0984 vs 0.0966 for MLP0, and 0.1038 vs 0.1120 for L1H2. Small interactions with non-circuit components account for the difference.

**Open.** Several non-circuit heads have small negative φ. In case 13, four have CIs excluding 0 at about 0.001, while their singleton values are about 1e-7. They may matter only once the circuit is already patched (untested). Case 13 is one sample of 1,000 pairs.

---

## 8. Monte Carlo node game: estimating φ by sampling coalitions

Implemented as `cf_shapley.compute_monte_carlo`. Used when there are too many components to enumerate all 2^n coalitions per pair (e.g. case 21, n = 20: about 10^6 coalitions per pair).

### 8.1 The estimator: Owen's multilinear form

Eq. 7 weights each coalition S ⊆ N∖{i} (N = all components) by w(|S|) = |S|!(n−|S|−1)!/n! (3.4). The same weights arise from a two-step draw:

1. draw q uniformly from [0, 1];
2. put each component j ≠ i in S independently with probability q.

For a fixed S with |S| = k, the probability is ∫₀¹ q^k (1−q)^{n−1−k} dq = k!(n−1−k)!/n! = w(k). So

    φ_i = E_{q ~ Unif[0,1]} E_{S ~ Bern(q)^{N∖{i}}} [ v(S ∪ {i}) − v(S) ]

which is Owen's multilinear form of the Shapley value. The estimator is the sample mean of the marginal Δ_i(S) = v(S ∪ {i}) − v(S) over such draws. It is unbiased for any number of samples.

### 8.2 Sampling design

- **Per component.** Every component i gets its own independent draws. No coalition is shared between components by design, so the estimates of different components are not correlated through shared draws.
- **Per pair.** Every (x, x') pair gets its own draws. For pair p, component i and sample s: draw S_{p,i,s}, then evaluate v(S) and v(S ∪ {i}) on that pair.
- **No stratification.** q is drawn fresh for each sample; nothing is binned.

### 8.3 Cost

Each marginal needs 2 patched passes. Per pair: 2 · n · m patched passes for m samples per component, plus 2 setup passes (the corrupt-input cache and the clean output) and 1 pass for v(all). A group drawn more than once is evaluated again; there is no deduplication. Rows of a forward pass can hold different pairs and different coalitions (`RowPatcher`, per-row masks).

### 8.4 Outputs and uncertainty

| Output | Meaning |
|---|---|
| `deltas` (P × m × n) | every sampled marginal Δ_i(S) |
| `phi_pairs` (P × n) | per-pair estimate: mean over that pair's m samples |
| `phi` (n) | mean of `phi_pairs` over pairs |
| `se_tot` | sd over pairs of `phi_pairs` / √P: pair variation and coalition sampling together |
| `se_mc` | coalition-sampling error alone: √( mean over pairs of the sample variance over m, divided by P·m ) |
| `phi_ci95` | 2.5 and 97.5 percentiles of φ̂ over bootstrap resamples of pairs |
| `delta_var` | Var[Δ_i] (Def. A.16): mean of Δ² over all samples and pairs, minus φ̂² |
| `v_all` | NTE of all components together, averaged over pairs |

Efficiency (Σ_i φ_i = v(all)) holds in expectation, not per sample, so Σ φ̂ only approaches `v_all` as m grows. The bootstrap resamples whole pairs, never single samples, because samples of one pair share that pair's inputs.

### 8.5 Pseudocode

    MONTE_CARLO_SHAPLEY(players, pairs, m):
      for each pair p = (x_p, x'_p):
        for each component i, s = 1..m:
          q ← Unif[0, 1]
          S ← { j ≠ i : Unif[0, 1] < q }
          Δ[p, s, i] ← NTE(S ∪ {i} | x'_p → x_p) − NTE(S | x'_p → x_p)     # 2.2; rows batched across pairs
        v_all[p] ← NTE(N | x'_p → x_p)
      φ̂      ← mean of Δ over p and s
      outputs ← as in 8.4

### 8.6 Status

Implemented and tested on tiny models:
- the coalition distribution equals the Shapley weights (`test_coalition_distribution_is_shapley_weight`);
- unbiasedness on random games;
- agreement with exact `compute` within 4 `se_mc` on the same pairs;
- null player: dead components get φ = 0 and Var[Δ] = 0 exactly;
- per-row masks agree with the exact global-mask values.

Not done: validation on the benchmark cases against exact values (e.g. case 13, where exact per-pair φ is stored), choosing m, and a stopping rule. Possible variance reductions, not implemented: antithetic pairs (S with its complement among the other components), sharing one draw across all components (n + 1 passes per draw instead of 2n), stratifying q, and stratifying by coalition size.
