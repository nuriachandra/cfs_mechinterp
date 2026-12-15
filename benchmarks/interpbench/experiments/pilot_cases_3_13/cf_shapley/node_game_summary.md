# Node-game counterfactual Shapley values: InterpBench cases 3 and 13

> **Note (2026-11-19 restructure):** paths below were updated to the new layout. `causal_shapley/node_shapley.py` is now `methods/cf_shapley/cf_shapley.py` (method) + `benchmarks/interpbench/run_cf_shapley.py` (runner); `acdc_run/` is now `benchmarks/interpbench/experiments/pilot_cases_3_13/acdc/`, `causal_shapley/results/` is `benchmarks/interpbench/experiments/pilot_cases_3_13/cf_shapley/`, `eval_main16/` is `benchmarks/interpbench/experiments/main16/`.

The players are 10 components (L0H0-L0H3, MLP0, L1H0-L1H3, MLP1). The values are exact Shapley values over all 1,024 coalitions for each (clean, corrupted) pair. A coalition is patched by giving each member its output on the corrupted input. The value is v(Z) = D(patched output; clean output), where D is KL(clean‖patched) for case 13 and squared error for case 3, averaged over non-BOS positions. Models and `edges.pkl` ground truth come from HF (`cybershiptrooper/InterpBench`). Task labels are never used. Code: `causal_shapley/node_shapley.py`. Design: `causal_shapley/pseudocode.md`.

## Commands and runtimes

Both runs were made from the old `causal_shapley/` directory with `/Users/alina/miniconda3/envs/interpbench/bin/python`, on CPU with the default batch size of 8192 and 1000 bootstrap resamples (seed 0).

| Case | Command | Pairs | Runtime |
|---|---|---|---|
| 13 | `node_shapley.py --case 13 --pairing index --n-samples 1000` (now `run_cf_shapley.py`) | 1,000 (i-th clean with i-th corrupted) | 34 s |
| 3 | `node_shapley.py --case 3 --pairing all` | 65,536 (all 256 × 256) | 303 s (307 s wall time); log in `node_game_case3.log` |

Case 3's clean and corrupted sets are each exactly the 256 unique inputs and are the same set, so `--pairing all` is the full product over P(U). Its 256 pairs with x = x' are kept and contribute v = 0.

## Results

**Case 3** (regression). Ground truth = {MLP0, L1H2}. v(all) = 0.2068.

| Player | GT | φ | 95% CI (see caveat) | share of v(all) |
|---|---|---|---|---|
| L1H2 | yes | 0.1120 | [0.1111, 0.1129] | 0.541 |
| MLP0 | yes | 0.0966 | [0.0958, 0.0974] | 0.467 |
| L1H0 | | 0.00242 | [0.00241, 0.00244] | 0.012 |
| L1H3 | | −0.00192 | [−0.00194, −0.00189] | −0.009 |
| L0H0 | | −0.00145 | [−0.00147, −0.00144] | −0.007 |
| L0H1 | | −0.00062 | [−0.00063, −0.00061] | −0.003 |
| L1H1 | | −0.00029 | [−0.00030, −0.00029] | −0.001 |
| L0H2 | | −0.00029 | [−0.00029, −0.00029] | −0.001 |
| L0H3 | | 0.00023 | [0.00022, 0.00023] | 0.001 |
| MLP1 | | 0.00019 | [0.00018, 0.00019] | 0.001 |

**Case 13** (classification). Ground truth = {L0H0, L0H1, MLP0, MLP1}. v(all) = 49.56.

| Player | GT | φ | 95% CI | share of v(all) |
|---|---|---|---|---|
| MLP1 | yes | 20.48 | [19.93, 21.12] | 0.413 |
| MLP0 | yes | 20.15 | [19.62, 20.74] | 0.407 |
| L0H1 | yes | 6.00 | [5.75, 6.24] | 0.121 |
| L0H0 | yes | 2.92 | [2.78, 3.06] | 0.059 |
| L0H3 | | 0.0038 | [0.0019, 0.0058] | 0.0001 |
| L0H2 | | −0.0019 | [−0.0026, −0.0012] | −0.00004 |
| L1H3 | | 0.0017 | [0.0001, 0.0033] | 0.00003 |
| L1H2 | | −0.0016 | [−0.0027, −0.0004] | −0.00003 |
| L1H1 | | 0.0013 | [−0.0010, 0.0036] | 0.00003 |
| L1H0 | | 0.0011 | [−0.0015, 0.0039] | 0.00002 |

## Recovery and comparison with ACDC

| Case | Node AUROC, score = abs(φ) | Top-k = GT? | Gap: smallest GT score / largest non-GT score | ACDC node AUROC vs HF GT |
|---|---|---|---|---|
| 3 | 1.000 | yes (k = 2) | 0.0966 / 0.0024 ≈ 40× | 1.000 |
| 13 | 1.000 | yes (k = 4) | 2.92 / 0.0038 ≈ 770× | 1.000 |

The ACDC numbers come from `benchmarks/interpbench/experiments/pilot_cases_3_13/acdc/results_hf_gt.csv`. The node curve reaches TPR 1 at FPR 0 for case 3 at thresholds 1e-3 to 0.1, and for case 13 at thresholds 1e-4 to 1. Both methods separate the nodes perfectly on both cases, so node AUROC cannot tell them apart here. The difference is in margin: the Shapley game separates the circuit by 1.5 to 3 orders of magnitude in a single exact computation, with no threshold sweep. Unlike this game, ACDC's node sets also count the input and output nodes. (`acdc_run/auroc.csv` reports repo ground truth, not HF ground truth: case 13 is 0.844 there.)

## Check against the hand derivation (pseudocode.md section 6)

Section 6 predicts v(MLP0, L1H2) = v(L1H2), so φ_MLP0 ≈ v(MLP0)/2 and φ_L1H2 ≈ v(L1H2) − v(MLP0)/2. From `node_game_case3_v_mean.npy`:

| | value |
|---|---|
| v(MLP0) | 0.1968 |
| v(L1H2) | 0.2023 |
| v(MLP0, L1H2) | 0.2055, which is 1.6% above v(L1H2), so the equality holds only approximately |
| v(all) | 0.2068 |
| v(all except MLP0 and L1H2) | 0.00028 |
| Predicted vs actual φ_MLP0 | 0.0984 vs 0.0966 (−1.9%) |
| Predicted vs actual φ_L1H2 | 0.1038 vs 0.1120 (+7.8%) |

The prediction holds qualitatively. The two GT components dominate, the other eight heads and MLPs together have v ≈ 0.0003, and φ_L1H2 > φ_MLP0 for the predicted reason (v(L1H2) > v(MLP0), and almost all of MLP0's effect goes through L1H2). The quantitative gap has two sources. First, MLP0 has a small route to the output that bypasses L1H2 (v(MLP0, L1H2) > v(L1H2)). Second, the eight "inert" components interact with the circuit: v(all) exceeds v(L1H2) by 0.0045, and the non-GT φ sum to −0.0017. That last figure is a residual from the totals, not a separate attribution.

## Code review

I found no bugs and made no changes to `node_shapley.py` (now `methods/cf_shapley/cf_shapley.py`). These checks were run with a scratch script, not saved to the project:

- **Weight matrix.** `v @ W` equals brute-force enumeration over all permutations on random games with n = 1, 2, 3, 5, 7. A dummy-player game confirms that bit i of the mask is player i for all 10 players.
- **Hook patching.** `coalition_values` matches an independent implementation on both HF models, on 27 coalitions each (single heads, single MLPs, several heads in one layer, the full set, and random masks). The independent implementation patches per-head `hook_z` and `hook_mlp_out`. One hook is shared by heads and MLPs only by name lookup. The per-head clone accumulates correctly when several heads in one layer are patched.
- **`--pairing all`.** `repeat_interleave(len(corrupt))` combined with `repeat(len(clean), 1)` gives every (clean, corrupted) combination exactly once.
- **Efficiency assert.** It is correct, but it holds by the algebra of W whatever the hooks do, so it does not test the patching. The patching is tested by the full-patch invariant (patching every component plus the embeddings reproduces f(x')) and by the independent check above.

## Caveats

- **Case 3 CIs are not sampling uncertainty.** The 65,536 pairs are the whole population, so φ is exact. The bootstrap resamples pairs as if they were i.i.d. They are not: each x and each x' appears in 256 pairs. The intervals describe how much the result depends on the particular pairs used, not estimation error. "Excludes 0" means nothing for case 3. Every non-GT φ there is nonzero by exact computation and at most 1.2% of v(all).
- **Case 13 uses one seed and one pairing.** It is based on 1,000 index-matched pairs: 971 unique clean inputs, 975 unique corrupted inputs, and no pair with x = x'. It has not been repeated with another seed or with shuffled pairing. Its CIs are ordinary pair-bootstrap intervals.
- **Negative φ on non-circuit heads.** Four non-GT heads in case 13 have CIs that exclude 0: L0H2 (−) and L1H2 (−), and L0H3 (+) and L1H3 (+). These are real effects of size about 1e-3 to 4e-3 nats, below 0.01% of v(all), not noise. In case 3, five non-GT components have negative φ, the largest being L1H3 at −0.9% and L0H0 at −0.7%. Their singleton values are about 1e-7 to 6e-5, far below |φ|. This suggests (an inference, not tested) that these components matter only in coalitions where GT components are already patched, that is, on off-distribution residual streams, where they partly compensate. Ranking by abs(φ) is unaffected.
- **Positional-edge limitation (design doc section 5).** Patching the positional contribution with x' changes nothing, because every input has the same length. In case 3, the GT edge `hook_pos_embed → L1H2` would get φ = 0 in an edge game. The node game scores L1H2 as a whole, so this does not cause a false negative here. It will matter for the edge game.
- **Case 13 KL scale.** v(all) ≈ 49.6 nats per position. This is consistent with very confident output logits but large, and I have not checked it against the logit scale.
- **Node-only comparison.** These results say nothing about edge-level recovery, which is where ACDC is imperfect on case 13 (edge FPR 0.021 against HF GT).
