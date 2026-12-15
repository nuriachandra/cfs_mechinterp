# Plan: a q/k/v-split CF Shapley game for IOI on GPT-2 small

Status: **implemented 2026-12-09** (plan written 2026-12-08), with the changes listed in "Implementation" below. The node counts in section 0 were checked against
ACDC's released ROC points: every node TPR is a multiple of 1/196 and every FPR of 1/826. Everything else marked
"not measured" or "not verified" is as stated.

## Implementation (2026-12-09)

Built:
- `cf_shapley.get_qkv_players(model)` (**new**): 432 q/k/v players (`blocks.L.attn.hook_q/k/v`, one head each) + 12
  MLPs. `get_players` is unchanged.
- `cf_shapley.compute` and `cf_shapley.compute_monte_carlo` (**changed**): new optional `players=None` argument;
  the default is `get_players(model)`, so existing calls give identical results. No other library change:
  `RowPatcher`, `CoalitionPatcher` and `check_full_patch` work on q/k/v hooks as they are.
- `ioi_gpt2_small.qkv_ground_truth(model)` (**new**): the 74 path-level positives, read from ACDC's
  `get_ioi_true_edges` (q/k/v inputs with a true edge from the embedding or a circuit head), not hard-coded.
- `run_cf_shapley_qkv.py` (**new**): path-level AUROC (74 of 432), head-level AUROC of |ϕ_q|+|ϕ_k|+|ϕ_v| (26 of 144),
  and the correlation with the whole-head run. Runs with `use_attn_result=False`.
- Tests (**new**): `methods/cf_shapley/tests/test_qkv_players.py` (labels; q patch = q-input patch; head game is
  a coarsening; full patch reproduces f(x'); null q/k players; Monte Carlo vs exact) and `test_qkv_ground_truth`.

Dropped or deferred, and why:
- **ACDC node mapping (sections 1 table, 4a–d).** The node ground truth is whole heads (finding 2), so scoring the
  q/k/v game in ACDC's node set still needs an arbitrary rule for `hook_result` and gives MLPs free positives:
  the same kind of mapping as the head game's 7-node copy, which is not a legitimate comparison. A fair node
  comparison needs ACDC's own per-node output, i.e. running ACDC through the adapter.
- **576-player game.** Duplicate players split credit; not built.
- **Memory change in `compute_monte_carlo` (2.6).** Not needed at `pair_batch=10`: the masks are ~20 MB.
- **Vectorized `_patch` (2.4).** Not needed: measured 2.0 ms per pass on MPS (head game 1.8 ms).

## 0. Findings that shape the plan

1. **ACDC's node set has 1022 nodes, 196 of them ground truth.** `filter_nodes` (acdc_utils.py) renames
   `blocks.L.hook_q_input` to `blocks.L.hook_q`, without `.attn.`, so it stays separate from the projection node
   `blocks.L.attn.hook_q`. Each head therefore has 7 nodes: `attn.hook_{q,k,v}`, `hook_{q,k,v}` and
   `attn.hook_result`. Total: 144 × 7 + 12 MLP outputs + `blocks.0.hook_resid_pre` + `blocks.11.hook_resid_post` =
   1022. Ground truth: 26 × 7 + 12 + 2 = 196. The `mlp_in → mlp_out` rename in `filter_nodes` never runs
   (`node[0].split()[1]` raises and the exception is caught), so `mlp_in` nodes are just dropped.
2. **The node-level ground truth is whole heads.** Every circuit head has all 7 nodes positive and every other
   head none: `get_ioi_true_edges` removes only `resid_pre → head` and `head → head` edges into circuit heads, and
   keeps the MLP → q/k/v input edges and the internal `q_input → q` edge. E.g. induction head 5.5's query input has
   5 MLP in-edges and no head in-edge, yet its q nodes are positive. Consequence: the 156-player head game is
   already scored **exactly** in ACDC's node set. A q/k/v-split game cannot improve that match, and could lower the
   node AUC by giving a circuit head's unused paths (e.g. induction q) small scores. Its value is in saying which
   input path matters, a stricter path-level check (4d), and as a step toward the edge game.
3. **AUC procedure.** ACDC's released point lists include (0,0) and (1,1). The Pareto filter is
   `discard_non_pareto_optimal` in `notebooks/make_plotly_plots.py` of the ACDC source (a checkout is at
   `/Users/alina/miniconda3/envs/interpbench/src/Automatic-Circuit-Discovery`, commit 78560d76a2b7); it is not in
   the installed package. `pessimistic_auc` is in `acdc/acdc_graphics.py` and asserts monotone input. Edge counts:
   1041 non-placeholder ground-truth edges, 1131 including placeholders.

## 1. Players

**The variable.** Player `L.h.q` is the query input of head h in layer L. With split inputs, TransformerLens gives
each head its own copy of `resid_pre_L`, applies LayerNorm to that copy, then `W_Q[h]`, `b_Q[h]`. Patching the
player sets that copy to its value on the corrupt input x′, for head h only, at all positions. In ACDC's terms this
cuts every incoming edge of that q-input node at once (embedding and MLPs included).

**Interaction with other players in the coalition.** If `L.h.q ∈ Z` it is fixed at its x′ value regardless of
upstream patches, which is what Eq. 5's Y_{Z(u′)}(u) requires. If not, it recomputes from the (possibly patched)
residual stream. Heads in the same layer are independent, since each copy is normalized separately.

**Implementation (recommended): patch `blocks.L.attn.hook_q/k/v[:, :, h]`, not `hook_q_input`.** `q[h]` is a
deterministic function of that head's q-input copy alone, so fixing `q[h]` at its x′ value has the same downstream
effect as fixing the input. Consequences: no `set_use_split_qkv_input(True)`; x′ caches are `[B, pos, 12, 64]` per
letter per layer; the existing per-head slice assignment in `RowPatcher._patch` / `CoalitionPatcher._patch` works
unchanged. GPT-2 small has no rotary embeddings (rotary would act after `hook_q` and depend only on position, so
the equivalence would still hold). The literal `hook_q_input` patch is kept only as a test oracle (T2).

**Player sets.**
- **444 = 432 q/k/v + 12 MLPs (primary).** Patching all of a head's q, k and v gives exactly its output on x′, so
  for any head-game coalition Z, v_head(Z) = v_qkv(expand(Z)): the head game is a coarsening of this one.
- **576 = 432 + 144 head outputs + 12 MLPs (optional).** The output player duplicates its inputs
  (v(S ∪ {out_h}) = v(S ∪ {out_h, q_h, k_h, v_h})), so Shapley splits a head's credit between duplicates and both
  become harder to read. Only benefit: a direct score for the `attn.hook_result` node. 30% more passes.
- MLPs stay whole players (`blocks.L.hook_mlp_out`). The embedding is not a player.

**Mapping to ACDC nodes** (444 game, s = |φ|):

| ACDC node | Score |
|---|---|
| `blocks.L.attn.hook_q[h]` and `blocks.L.hook_q[h]` (same for k, v) | s(L.h.q) |
| `blocks.L.attn.hook_result[h]` | max(s_q, s_k, s_v) as the pre-registered primary; sum as a sensitivity check (576 game: s(out_h)) |
| `blocks.L.hook_mlp_out` | s(MLP L) |
| `blocks.0.hook_resid_pre`, `blocks.11.hook_resid_post` | +inf (always included) |

## 2. Code changes (`methods/cf_shapley/` stays benchmark-agnostic)

1. `get_players(model, split_qkv=False, head_outputs=True)`: forward order; per layer, per head
   `(f"L{l}H{h}.q", f"blocks.{l}.attn.hook_q", h)`, `.k`, `.v`, then optionally the output, then the MLP. Defaults
   reproduce today's 156 players. Assert no grouped-query attention.
2. `compute`, `compute_monte_carlo`, `coalition_values` take `players=None` (default `get_players(model)`).
3. Require `model.cfg.use_attn_result` only if some player hooks `hook_result`. Without it the 444 game skips a
   `[B, 15, 12, 768]` tensor per layer, which may make it faster per pass than the head game (not measured).
4. `RowPatcher` / `CoalitionPatcher`: no logic change; update docstrings. Optional: vectorize `_patch` (one masked
   index-copy per hook instead of one per member: ~444 small kernel launches per pass otherwise). Avoid `t.where`
   (MPS bug noted in the code). Test against the loop version.
5. `check_full_patch`: no change needed (patching every q, k, v, MLP and the embeddings reproduces `model(x′)`).
   Add a test.
6. **Memory in `compute_monte_carlo` (needed).** `without` and `with_i` are `(pair_batch, n, m, n)` bool arrays:
   5.0 GB each at n = 444, m = 100, pair_batch = 256 (0.5 GB at m = 10). Build masks per pair or small chunk, keeping
   the RNG call order (pair, player, sample) so existing seeds give identical numbers; or cap `pair_batch` at ~8–16.
7. Caches are small via the `hook_q` route (~106 MB at pair_batch 256). The literal split-input route would add
   ~6 tensors of `[rows, 15, 12, 768]` per layer per pass (~140 MB each at row_batch 256); on MPS probably
   row_batch ≤ 128 and slower.
8. `evaluation/components.py`: add `head_of(label)` stripping `.q/.k/.v`, for head-level rollups.
9. IOI adapter: `acdc_node_sets()` (build the correspondence, mark only true edges present, return
   `filter_nodes` of all and present nodes), `player_to_acdc_nodes(label)`, the ROC code (section 4), and
   `--players head|qkv|qkv+head` in the run script.

## 3. Cost

Per pair 2·n·m + 1 patched passes (+2 setup). 100 pairs, at the measured 2.2 ms/pass of the head game (MPS,
row_batch 256), which is **not measured** for the q/k/v games:

| Game | n | m = 10 | time | m = 100 | time |
|---|---|---|---|---|---|
| head (reference) | 156 | 312,100 | 11 min | 3,120,100 | 1.9 h |
| q/k/v + MLP | 444 | 888,100 | 33 min | 8,880,100 | 5.4 h |
| q/k/v + out + MLP | 576 | 1,152,100 | 42 min | 11,520,100 | 7.0 h |

Last-position-only logits should cut time and memory (not measured). Benchmark one batched pass per variant
before choosing m.

## 4. Scoring against ACDC's ground truth

a. Node sets from `acdc_node_sets()`; assert 1022 / 196 / 26 `attn.hook_result` nodes.
b. Scores per node via the table in section 1; assert every node gets exactly one score.
c. Thresholds: every distinct node score and +inf. TPR = |pred ∩ GT| / 196, FPR = |pred \ GT| / 826 (as
   `get_node_stats`). Add (0,0) and (1,1); apply `discard_non_pareto_optimal` (copied verbatim, MIT, with
   attribution) then `acdc.acdc_graphics.pessimistic_auc`; plot against ACDC's released points.
d. Our own choices, to state in the write-up: +inf for embedding and `resid_post`; the `result` rule (max vs sum);
   MLPs are positives by construction; both names of each q/k/v node share one score (counted twice, as ACDC does).
   Optional stricter **path-level** check (ours, not ACDC's): positives are the q/k/v inputs named in
   `special_connections`, i.e. every circuit head's q, k, v except the 4 induction heads' q (74 of 432); report it
   alongside the ACDC node AUC, never instead. Also report head-level AUROC (26 of 144) with s_q + s_k + s_v.

## 5. Tests

Tiny models with 1 head per layer so exact `compute` is feasible (n = 8 or 10); the q/k/v equivalence tests need
`normalization_type="LN"`.

- T1: `get_players(split_qkv=True)` count, order, labels; defaults unchanged.
- T2: patching `attn.hook_q[h]` equals literally patching `hook_q_input[h]` (split inputs on), random coalitions.
- T3: patching {q_h, k_h, v_h} equals patching `hook_result[h]`; v_head(Z) = v_qkv(expand(Z)).
- T4: empty coalition NTE = 0; full patch + embeddings reproduces `model(x′)`; leaving out the v players fails.
- T5: per-row masks equal global masks; vectorized `_patch` equals the loop.
- T6: null players: `W_Q[h] = b_Q[h] = 0` (uniform attention) gives φ_q = φ_k = 0 and Var[Δ] = 0, φ_v ≠ 0.
- T7: Monte Carlo within 4 `se_mc` of exact; efficiency for exact; the 576 duplication identity.
- T8 (IOI): node sets 1022 / 196; q nodes distinct after `filter_nodes`; mapping covers the universe; released
  points reproduce 0.869 / 0.880 / 0.589 / 0.777; denominators 826 / 196; a perfect scorer gives AUC 1.
- T9 (slow): `check_full_patch` and the empty-coalition assert on real IOI pairs, CPU and MPS.
- T10: per-pair mask generation keeps old seeds' outputs bitwise identical.

## 6. Risks and open questions

1. Limited value at node level (finding 2): decide whether the goal is path attribution or edge-game groundwork.
2. Monte Carlo noise at n = 444: pilot (m = 10, 20 pairs) and compare `se_mc` with |φ| of ground-truth heads.
3. Tolerances on GPT-2 (not verified): `check_full_patch` (atol 1e-4) and the empty-coalition assert (1e-6) may
   be too tight on logits of order 100, especially on MPS with different batch compositions. Applies to the head
   game too.
4. Pareto filter copied, not imported: pin commit 78560d76a2b7.
5. Pairs are by index, not independent draws; prompts have no BOS, so use the last-position `nte_fn`.
6. In the 576 game φ_out is not "the head's importance" (credit split between duplicates).
7. Not measured: pass time for any q/k/v variant; speed-ups from `use_attn_result=False` or last-position logits.
