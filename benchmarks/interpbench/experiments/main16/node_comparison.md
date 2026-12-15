# Node-level comparison: ACDC vs CF Shapley (counterfactual Shapley values) on InterpBench

15 of the 16 main SIIT models (case 21 skipped: exact CF Shapley with 20 players is too slow). Ground truth is the set of components in the HuggingFace `edges.pkl`. Each model has 10 components (L0H0–L0H3, MLP0, L1H0–L1H3, MLP1). Source: `results.csv`.

- **ACDC:** threshold 0.01; a component is kept if it touches a kept edge.
- **CF Shapley:** exact node-level counterfactual Shapley values; a component is kept if |φ| ≥ 3% of the total effect v(all).
- Both thresholds were chosen on cases 3 and 13 (marked *).
- **Node AUROC** is threshold-free: the probability that a random ground-truth component ranks above a random other one. ACDC's comes from its 16-threshold sweep (pessimistic AUC); CF Shapley's from |φ| directly (ties count half).
- No method missed a ground-truth component in any case (recall 1.0), so every error is an extra component.

| Case | Ground truth | ACDC accuracy | ACDC node AUROC | ACDC extra components | CF Shapley accuracy | CF Shapley node AUROC | CF Shapley extra components | Better (accuracy) |
|---|---|---|---|---|---|---|---|---|
| 3* (regression) | L1H2, MLP0 | 1.0 | 1.000 | none | 1.0 | 1.000 | none | tie |
| 4 (regression) | L1H0, L1H1, MLP0, MLP1 | 1.0 | 1.000 | none | 0.9 | 1.000 | L0H1 | **ACDC** |
| 8 | MLP0 | 1.0 | 1.000 | none | 1.0 | 1.000 | none | tie |
| 11 | L1H0, MLP0 | 0.9 | 1.000 | MLP1 | 1.0 | 1.000 | none | **CF Shapley** |
| 13* | L0H0, L0H1, MLP0, MLP1 | 1.0 | 1.000 | none | 1.0 | 1.000 | none | tie |
| 18 | MLP0, MLP1 | 0.7 | 1.000 | L0H0, L0H1, L0H3 | 0.7 | 1.000 | L0H0, L0H2, L0H3 | tie |
| 19 | L0H0, MLP0 | 0.6 | 1.000 | L0H1, L0H2, L1H0, L1H1 | 0.9 | 1.000 | L0H1 | **CF Shapley** |
| 20 | MLP0 | 0.6 | 1.000 | L0H1, L0H2, L0H3, MLP1 | 0.5 | 1.000 | L0H0, L0H1, L0H2, L0H3, MLP1 | **ACDC** |
| 26 | MLP0 | 0.8 | 1.000 | L0H2, L0H3 | 1.0 | 1.000 | none | **CF Shapley** |
| 29 | MLP0 | 0.7 | 0.667 | L0H1, L0H2, L0H3 | 0.6 | 1.000 | L0H0, L0H1, L0H2, L0H3 | **ACDC** |
| 33 | MLP0 | 0.2 | 0.222 | L0H0, L0H1, L0H3, L1H0, L1H1, L1H2, L1H3, MLP1 | 0.5 | 1.000 | L1H0, L1H1, L1H2, L1H3, MLP1 | **CF Shapley** |
| 34 | MLP0 | 0.6 | 0.667 | L0H0, L0H1, L0H2, L0H3 | 0.6 | 1.000 | L0H0, L0H1, L0H2, L0H3 | tie |
| 35 | MLP0 | 0.4 | 1.000 | L0H1, L0H2, L1H0, L1H1, L1H3, MLP1 | 1.0 | 1.000 | none | **CF Shapley** |
| 36 | MLP0 | 0.5 | 1.000 | L0H0, L0H1, L0H2, L1H1, L1H2 | 0.7 | 1.000 | L0H0, L0H1, L0H2 | **CF Shapley** |
| 37 | MLP0 | 0.3 | 1.000 | L0H0, L0H2, L0H3, L1H0, L1H2, L1H3, MLP1 | 1.0 | 1.000 | none | **CF Shapley** |
| **Mean** | | **0.687** | **0.904** | | **0.827** | **1.000** | | CF Shapley 7, ACDC 3, tie 5 |

## Differences

- **Ranking:** CF Shapley ranks the ground-truth components on top in every case (node AUROC 1.000 throughout), so a suitable cutoff always exists and its errors come only from where the 3% cutoff falls. ACDC has no per-component score; its AUROC comes from the threshold sweep, where higher thresholds keep only what ACDC judges most important. On cases 29, 33 and 34, no threshold in the sweep gives exactly the ground truth:
  - **Case 33 (0.222):** a real reversal. At thresholds 10 and 20, ACDC keeps MLP1 and L1H1 but not MLP0, the true component.
  - **Cases 29 and 34 (0.667):** ties, not reversals. MLP0 is kept at every threshold up to 100, but always together with three or four layer-0 heads, which ACDC never separates from it. The pessimistic AUC counts those ties against ACDC; counting ties as half would give about 0.83. CF Shapley also gives those heads 6-13% shares, but still ranks MLP0 above them.
- **Where the extra components are:** CF Shapley's extras are almost always layer-0 heads feeding MLP0. ACDC also adds layer-1 heads and MLP1, downstream of the circuit, in cases 19, 20, 33, 35, 36 and 37.
- **Largest gaps:** cases 35 and 37, where CF Shapley is exact and ACDC adds 6 and 7 components. ACDC's 0.01 threshold is tiny relative to these cases' KL scale.
- **ACDC's wins** (cases 4, 20, 29) are each by one component that sits just above CF Shapley's 3% cutoff.
- **Case 33** is the hardest case for both and ACDC's worst, consistent with the InterpBench paper's remark that ACDC does poorly there.

## Caveats

- 11 of the 15 cases have only one or two ground-truth components out of 10, so accuracy mostly measures false positives.
- Neither fixed threshold transfers well across cases; a different threshold changes the accuracies, though not CF Shapley's perfect ranking.
- One seed per method. Case 13 uses 1,000 sampled input pairs; case 3 uses all 65,536.
