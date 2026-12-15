# How ACDC's output maps to the InterpBench ground-truth graph

Paths are relative to `InterpBench/` unless they start with `site-packages/` (= `~/miniconda3/envs/interpbench/lib/python3.10/site-packages/`). Line numbers refer to the repo at HEAD 220791e and the installed git dependencies.

## 1. What ACDC outputs (raw)
`run acdc` wraps the LL model with `patchable_model(..., factorized=True, separate_qkv=True)` (`circuits_benchmark/commands/algorithms/acdc.py:146-152`) and calls AutoCircuit's `acdc_prune_scores` with a single tau (`acdc.py:165-172`).

- Edges are visited in reverse layer order (`site-packages/auto_circuit/prune_algos/ACDC.py:84`). An edge is dropped when `faith - prev_faith < tao` (`ACDC.py:166`).
- The score is `+inf` for kept edges and `tao` for dropped ones (`ACDC.py:87,169`). `build_circuit` keeps an edge when `score > threshold` (`circuits_benchmark/utils/auto_circuit_utils.py:21`), so a kept edge is one ACDC never dropped.
- Corruption is resample ablation of the source's output along that one edge, using the clean/corrupted datasets.
- **Granularity:** head-QKV and whole-MLP. Sources are `blocks.0.hook_resid_pre` (embed + pos-embed merged), `blocks.L.attn.hook_result[h]`, `blocks.L.hook_mlp_out`. Destinations are `blocks.L.hook_{q,k,v}_input[h]`, `blocks.L.hook_mlp_in`, and the final `blocks.{n-1}.hook_resid_post`. These are the 110 raw edges (case 3) reported by AutoCircuit. An example edge string is `A0.3->A1.3.V`.
- The result is a `Circuit` (a networkx DiGraph over `CircuitNode(name, index)`). It is saved as `final_circuit.pkl` (`acdc.py:174-175`) at the top of the `-o` directory, which is why each sweep point has its own `-o` directory.

## 2. Ground truth construction
`evaluate_hypothesis_circuit` (`circuits_benchmark/utils/circuit/circuit_eval.py:156-178`):

1. Builds the full LL circuit from `TLACDCCorrespondence.setup_from_model(ll_model, use_pos_embed=True)` (lines 165-168), i.e. every possible edge at ACDC hook level.
2. Calls `get_gt_circuit(hl_ll_corr, full_circuit, n_heads, case)` (`circuits_benchmark/utils/iit/_acdc_utils.py:105`).

`get_gt_circuit`:

- `case.get_ll_gt_circuit(granularity="acdc_hooks")` (line 123) returns the **Tracr** circuit at ACDC hook level (`tracr_benchmark_case.py:363-372`): the HL model's nodes and edges.
- `map_tracr_edges_to_ll_edges` (`_acdc_utils.py:50`, called at 127-128) translates each edge through `hl_ll_corr`. Each endpoint found in the correspondence becomes its LL node(s), split per head (`convert_LLNode_to_CircuitNodes`, line 36). Endpoints not in the correspondence keep their Tracr name, so embeds and resid nodes pass through as they are.
- **Leaf rule (lines 96-97):** any Tracr edge whose destination is Tracr's output node is redirected to the LL output node. This is how a depth mismatch is absorbed: a 1-layer Tracr model's edge to `blocks.0.hook_resid_post` becomes an edge to `blocks.1.hook_resid_post` in the 2-layer LL model.
- All other full-circuit edges are removed (line 139).

`hl_ll_corr` (`circuits_benchmark/utils/iit/correspondence.py`) comes from `case.get_correspondence`:

- Default: identity, so Tracr `(layer, attn, head j)` maps to LL head j and an MLP to the MLP (`_build_corr_combining_info`).
- `tracr_corr_override_info` hardcodes an override for case 3 only: `frac_prevs_1` is LL head 2.
- Case 13 uses the default mapping, Tracr head 0 to LL head 0. Case 3's correspondence is the override, as seen in `logs/run_case3_t0.1.log` (`index=[:, :, 2, :]`).

## 3. `prepare_circuit_for_evaluation`
Both the ground truth and the hypothesis go through this function, along with the full circuit (`circuits_benchmark/utils/circuit/circuit_eval.py:50-52`), defined in `circuits_benchmark/utils/circuit/prepare_circuit.py:6`:

- Drops edges leaving `*_input` nodes and QKV matrix nodes (lines 48-52), and edges leaving `hook_mlp_in` (line 54), i.e. internal node structure.
- Drops embed -> resid edges (line 57) and "ignorable" resid edges (line 60, `is_ignorable_resid_edge`).
- Renames `hook_embed`/`hook_pos_embed` to `blocks.0.hook_resid_pre` (line 63).
- **Promotes QKV to heads (lines 66-68):** any edge into `blocks.L.hook_{q,k,v}_input[h]` becomes an edge into `blocks.L.attn.hook_result[h]`. So Q, K and V edges from the same source collapse to one edge and the three-way head structure is gone.
- Edges into `hook_mlp_in` are rerouted to `hook_mlp_out` (line 69).

Result: a graph at **head / MLP node level**, as the paper's Appendix D describes. This is the granularity your notes describe ("nodes are a full component").

`promote_to_heads=True` is passed positionally to the parameter `remove_edges_from_qkv_inputs` (circuit_eval.py:50-52). The rerouting flags are separate and default to True, so promotion happens regardless. `calculate_fpr_and_tpr(promote_to_heads=True)` does what the paper says, but the flag is not an on/off switch for promotion: `promote_to_heads=False` would only turn off dropping the input edges, and `get_gt_circuit` raises for it anyway.

## 4. What is compared
`calculate_fpr_and_tpr` (`circuit_eval.py:42`) builds sets of prepared nodes and prepared edges for the hypothesis, the ground truth and the full circuit. TP/FP/FN/TN are set operations (lines 65-68, 87-91); TPR = TP/(TP+FN); FPR = FP/(FP+TN). Edges are `(CircuitNode, CircuitNode)` pairs, so head index and layer must match exactly. After preparation both models here have 53 candidate edges and 12 nodes. Case 3 has 4 ground-truth edges, case 13 has 3.

## 5. Consequence seen in these runs
Case 13: Tracr has 1 layer, the LL model has 2. Ground truth contains `mlp0 -> resid_post` (from the leaf rule above), but the model's own path goes `mlp0 -> mlp1 -> resid_post`. See `summary.md` section 6.
