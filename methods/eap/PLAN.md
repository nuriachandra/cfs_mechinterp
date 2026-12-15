# Plan: Edge Attribution Patching (EAP) on IOI / GPT-2 small

Status: plan only (2026-12-15). Sources: Syed, Rager & Conmy, "Attribution Patching Outperforms Automated
Circuit Discovery" (arXiv 2310.10348), and the authors' code, github.com/Aaquib111/edge-attribution-patching at
commit 7124ef8 (`utils/prune_utils.py`, `acdc_nodes(mode="edge")`).

## 1. What EAP is (from the paper)

For an edge E with activation e_clean on the clean prompt and e_corr on the corrupted prompt, EAP replaces the
activation-patching effect L(x_clean | do(E = e_corr)) − L(x_clean) (Eq. 1) with its first-order Taylor estimate
(Eq. 2):

    Δ_E L = (e_corr − e_clean)ᵀ ∂L(x_clean | do(E = e_clean)) / ∂e_clean

- "we always compute this score across a set of (x_clean, x_corr) pairs and take the mean."
- Circuit: "sort these scores and keep the top k edges", ranked by the absolute score |Δ_E L|; "we report results
  for all k values". No pruning of dangling edges in the paper (unlike Hanna et al.'s EAP-IG).
- L must be a task metric, not KL: KL and its gradient are zero at the clean point (Sec. 3.3).
- One backward pass suffices (App. F): for an edge into an input that is a sum of incoming edges (a head's q/k/v
  input, an MLP input, the final residual stream), the gradient with respect to the edge equals the gradient with
  respect to that input.

## 2. Our setup (same as ACDC and CF Shapley in this benchmark)

| Choice | Value | Why |
|---|---|---|
| Data | the adapter's 100 ABC validation pairs (scoring), 100 test pairs (faithfulness) | same prompts as ACDC and CF Shapley |
| Model | `ioi.load_model`, with split q/k/v inputs and `hook_mlp_in` turned on | same weights as the other methods |
| Metric L | logit difference IO − S at the last position, mean over pairs | our outcome; ACDC's IOI metric is its negative. Sign does not affect \|Δ\| |
| Score | signed Δ_E L averaged over pairs, then the absolute value for ranking | the paper's code: gradient of the batch-mean metric, summed over batch, positions and d_model |
| Graph | ACDC's q/k/v-split graph: 32,923 edges (below) | ACDC's ground-truth edges and node statistics apply directly |
| Circuits | top-k edges by \|Δ\|, every k | as in the paper |

The released notebooks differ from this (25 'mixed' prompts, an 'XYZ' corruption, a normalized logit difference),
so the paper's numbers are a sanity reference, not an exact target.

### The edges (counted from ACDC's own graph of GPT-2 small)

| Kind | From | To | Count | Gradient taken at | Activation difference taken at |
|---|---|---|---|---|---|
| addition | embedding (`blocks.0.hook_resid_pre`), head outputs (`attn.hook_result[h]`), MLP outputs | later heads' q/k/v inputs (`hook_q_input[h]` …), MLP inputs (`hook_mlp_in`), `blocks.11.hook_resid_post` | 32,491 | the receiving input | the sending output |
| internal | a head's q/k/v input | that head's q/k/v (`attn.hook_q[h]` …) | 432 | `attn.hook_q[h]` | `attn.hook_q[h]` |
| placeholder | q/k/v → head output, MLP input → output | | 444 | not scored (ACDC does not score them either) | |

For an addition edge u → v the score is Σ_{positions, d} ∂L/∂(input of v) · (out_u(x′) − out_u(x)), averaged over
pairs. For an internal edge the "edge" is the head's own q (or k, v), so its score is the node attribution of q:
Σ ∂L/∂q · (q(x′) − q(x)). This matches the authors' code (which uses clean − corrupt; we use corrupt − clean as in
Eq. 2, so that a positive score means patching raises L).

Head-level and q/k/v-level circuits are read from the kept edges with the same rules as for ACDC
(`evaluation.components.component_of`, `run_acdc.acdc_head_inputs`), so EAP, ACDC and CF Shapley are scored
identically. This also keeps EAP usable head-only on other benchmarks.

## 3. Code (new files only; nothing existing changes)

- `methods/eap/eap.py`, benchmark-agnostic:
  - `edge_list(model)`: enumerate the edges above from the model config (no dependency on the `acdc` package).
  - `edge_attribution_scores(model, clean, corrupt, metric_fn, batch_size)`: one forward pass on x′ caching
    sender outputs and q/k/v; one forward and one backward pass on x caching the same plus gradients at every
    receiving input and at q/k/v. Returns a signed score per edge, averaged over pairs (batches combined by
    pair-weighted mean).
  - `top_k_circuits(scores, ks)`: the kept edge set for each k.
  - An `ig_steps` argument reserved for EAP-IG (same code, gradients averaged over blended inputs), added later.
- `benchmarks/ioi_gpt2_small/run_eap.py`: scores on the 100 validation pairs; saves every edge's signed score to
  `results/eap/scores.json` with run time and number of passes.
- `compare.py`: add EAP to the ROC (heads, q/k/v inputs, and ACDC's edge and node level), the faithfulness curves
  (top-k circuits on the test prompts) and the cost table.

Cost: 2 forward + 1 backward pass per batch of pairs. Memory: gradients at 36 q/k/v inputs of shape
[pairs, 15, 12, 768] ≈ 2 GB at 100 pairs in float32; batch 25 on the Mac.

## 4. Unit tests (`methods/eap/tests/`)

Tiny models (1–2 layers, 2 heads, d_model 8) in float64 unless stated.

1. **Edge set equals ACDC's.** `edge_list` on GPT-2 small and on a tiny model gives exactly the non-placeholder
   edges of `acdc.TLACDCCorrespondence.setup_from_model` (32,923 on GPT-2 small), with the same kinds.
2. **First-order Taylor check (main correctness test).** For random edges of every kind, patch only that edge a
   small step towards its corrupted value with an independent implementation (receiver input +
   ε·(out_u(x′) − out_u(x)) for an addition edge; q + ε·(q(x′) − q(x)) for an internal edge) and check
   (L(ε) − L(0)) / ε → Δ_E L as ε → 0 (central differences, ε = 1e-4, relative tolerance 1e-4). This tests the
   gradient, the edge semantics and the sign at once.
3. **Exact where L is linear.** In a tiny model without LayerNorm, L is linear in `hook_resid_post`, so for edges
   into the final residual stream EAP equals full activation patching (Eq. 1) exactly.
4. **Null edges.** Zeroing a head's W_O gives zero scores on all its outgoing edges; zeroing W_Q and b_Q gives a
   zero score on its internal q edge; corrupt = clean gives all scores zero.
5. **Batch invariance.** Scores are the same whether the pairs are scored in one batch or several.
6. **Agreement with the authors' code.** On a tiny model, the authors' `acdc_nodes(mode="edge",
   attr_absolute_val=False)` (cloned at commit 7124ef8, test skipped if not present) gives the same scores up to
   their sign (clean − corrupt) and their sum-over-batch scaling.
7. **Paper-level checks on IOI (slow, GPT-2 small).** Reproduces two qualitative findings of the paper (Fig. 10):
   negative name mover edges have mostly positive scores (patching them raises the logit difference) and name
   mover edges mostly negative. Reports the edge-level AUC against ACDC's ground truth next to the paper's 0.904
   (no strict threshold: data and corruption differ).

## 5. Outputs for the comparison

- ROC and pessimistic AUC (ACDC's procedure) at head level (26 of 144), q/k/v-input level (74 of 432), and ACDC's
  edge (1,041 of 32,923) and node levels, by sweeping k.
- Faithfulness on the test prompts for top-k circuits (heads + MLPs, and q/k/v inputs + MLPs).
- Cost: passes and wall time.
- Diagnostic (not a test): EAP score against true single-edge activation patching for a few hundred edges, to
  report how well the linear estimate holds on IOI (the paper finds R² = 0.27 on Docstring).
