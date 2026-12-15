# Plan: CF Shapley with edges as players (IOI, GPT-2 small)

Status: plan only (2026-12-15). Goal: give CF Shapley an edge ranking, so it can be compared with ACDC, EAP and
EAP-IG on the edge axis of the faithfulness plot (Hanna et al. 2024, Fig. 3) and on ACDC's edge and node levels.

## 1. The game

- **Players:** edges of ACDC's q/k/v-split graph (`methods.eap.eap.edge_list`): 32,491 edges from a sender output
  (embedding, head output, MLP output) into a later input (a head's q/k/v input, an MLP input, the final residual
  stream), plus 432 internal edges (a head's q/k/v input -> its q/k/v). Restricted version: section 3.
- **Patching a coalition S of edges:** run on the clean prompt x and rebuild every input from its incoming edges: an
  edge in S carries the sender's output on the corrupted prompt x'; any other edge carries the sender's output on
  the current run. An internal edge in S sets that q/k/v to its value on x'. This is exactly the intervention of
  `evaluation/edge_faithfulness.py` with "kept" = all edges not in S.
- **Value:** v(S) = NTE (Eq. 5) = logit difference on x − logit difference with S patched, per pair, averaged over
  pairs (Eq. 6). v(∅) = 0, and v(all edges) = LD(x) − LD(x') exactly, since patching every edge is the corrupted run.
- **Estimator:** `compute_monte_carlo` unchanged in logic: for each pair and each edge i, m coalitions drawn with
  Owen's form (q ~ U[0,1], every other edge in S with probability q), marginal v(S ∪ {i}) − v(S). Outputs as now
  (phi, se_mc, delta_var, bootstrap CI).

## 2. Code (new functions; nothing existing changes)

- `methods/cf_shapley/cf_shapley.py`
  - **New `EdgeRowPatcher(model, x, x_corrupt, nte_fn, players)`**: same interface as `RowPatcher.values(rows,
    masks)`, but each row's mask is over edges. Per receiving input it subtracts, for that row, the sum over patched
    incoming edges of (live sender output − corrupted sender output), as `EdgeCircuitEvaluator` does, with per-row
    masks: einsum "s r p d, r s h -> r p h d" over a buffer of sender differences filled in forward order.
  - **New `get_edge_players(model, restrict_to=None)`**: labels and edge keys; `restrict_to` selects the
    restricted game.
  - **Changed (flagged), `compute_monte_carlo`:** a `patcher_cls` argument (default `RowPatcher`) so the edge patcher
    can be plugged in; default behaviour identical.
- `benchmarks/ioi_gpt2_small/run_cf_shapley_edges.py`: runs the game, writes `results/cf_shapley_edges_m{m}.json`
  (+ deltas, possibly float16 or per-edge summaries only if large: 100 pairs × m × 32,923 floats = 1.3 GB at m = 10
  in float32, so store phi_pairs (13 MB) instead of all deltas, and per-edge se_mc / delta_var).
- `compare.py`: add "CF Shapley (edges)" like EAP: entry ranks for heads, q/k/v inputs, ACDC nodes; |phi| ranking
  for ACDC edges; top-k edge circuits for faithfulness.

## 3. Restricted game first

Players: edges among a candidate set C, chosen from the existing component runs (m = 100): the top 40 heads by
|phi| (whole-head game), all 12 MLPs, the embedding and the final residual stream. That is the edges whose sender and
receiver are both in C, plus the internal q/k/v edges of the C heads: roughly 3,000–4,000 players. Edges outside the
player set are never patched (they keep clean values), so v measures what the edges among C do, with the rest of the
model intact. Edges outside C get no score; for ROC they rank last, which must be stated. Selecting C with CF
Shapley itself is fine for faithfulness and for CF Shapley's own edge ranking, but the ACDC edge-level AUC of a
restricted run is optimistic on recall outside C and must be labelled.

## 4. Cost (to be measured, not assumed)

Passes per pair: 2 · n · m + 1.

| Game | n | m | Passes, 100 pairs |
|---|---|---|---|
| Restricted (C ≈ 40 heads + MLPs) | ~3,500 | 20 | ~14 M |
| Full | 32,923 | 10 | ~66 M |
| Full | 32,923 | 2 (pilot) | ~13 M |

Per-row edge masks cost more per pass than component masks (one einsum per input instead of slice copies). The
pilot (section 6, step 3) measures passes per second on the H100 with batch rows 1024–4096 before anything long is
started. Memory per batch of R rows: the sender-difference buffer, 157 × R × 15 × 768 floats (~7 GB at R = 1,024 in
float32), so R ≈ 1,024 on an 80 GB H100.

## 5. Tests (`methods/cf_shapley/tests/test_edge_game.py`, tiny float64 models)

1. **Row patcher = evaluator:** for random rows and coalitions, `EdgeRowPatcher` gives the same NTE as
   `EdgeCircuitEvaluator` with kept = complement (and the same as patching the edges one row at a time).
2. **Endpoints:** v(∅) = 0; v(all edges) = LD(x) − LD(x') exactly.
3. **Exact Shapley on a tiny graph:** a 1-layer, 1-head, attention-only model has 8 edges (embedding -> q/k/v
   inputs, 3 internal edges, embedding and head -> final residual), so all 256 coalitions can be enumerated: exact
   `compute`-style Shapley (via `shapley_weight_matrix`) vs Monte Carlo within 4 se_mc; efficiency
   Σ phi = v(all).
4. **Consistent with the component game:** patching all edges into a head's q input equals patching that q/k/v
   player; patching all of a head's input and internal edges equals patching the whole head.
5. **Null edges:** a head with W_O = 0 gives phi = 0 and Var[Δ] = 0 for all its outgoing edges.
6. **Restricted game:** edges outside the player set are never patched (a coalition of all players equals the
   evaluator with only those edges corrupted).

## 6. Steps

1. Implement `EdgeRowPatcher`, `get_edge_players`, the `compute_monte_carlo` hook; tests 1–6.
2. Restricted game on the Mac (m = 10, 20 pairs) to check the pipeline end to end; then on the H100 (m = 20,
   100 pairs).
3. Pilot of the full game on the H100: 10 pairs, m = 2. Report passes per second and projected time for m = 10 on 100
   pairs; decide with the user whether to run it.
4. Add both to compare.py: ROC (heads, q/k/v inputs, ACDC edges, ACDC nodes) and the faithfulness curves on all
   three axes.

## 7. Open questions

- m for 32,923 players: most edges are near-null, so their marginals are near 0 in every coalition and se_mc is
  small; the few important edges need enough samples. Check se_mc against |phi| for the top edges in the pilot.
- Sampling: per-player Owen draws only (each player its own independent coalitions), as in the component games.
  Permutation sampling is not an option (decided 2026-12-15): if the full game is too slow, use the restricted game
  or fewer pairs, not shared coalitions.
- The Owen value (edges grouped by component) would make edge scores consistent with the component scores; same
  cost as the full game; not planned.
