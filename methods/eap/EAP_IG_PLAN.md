# Plan: EAP with Integrated Gradients (EAP-IG) on IOI / GPT-2 small

Status: plan only (2026-12-15). Extends `methods/eap/eap.py` (plain EAP, see `PLAN.md`); no separate codebase.

Sources
- Hanna, Pezzelle & Belinkov, "Have Faith in Faithfulness" (COLM 2024, arXiv 2403.17806v2). Quotes below are
  verbatim from the extracted text (`papers_dl/eapig.txt`; Eq. 3 checked against the PDF, p. 4).
- Authors' library github.com/hannamw/EAP-IG (= `eap-ig`), cloned to `scratchpad/eapig_repo/eap-ig`:
  - **paper-era commit `0edbdd72e3683db69c363a23deb1775f44ec8376`** (2024-03-29), the version pinned as a submodule
    by the experiment repo github.com/hannamw/eap-ig-faithfulness at `d42fea6aa2c7acca39007c9c94923770669cb9ae`
    (2024-07-11). Files `eap/attribute.py`, `eap/attribute_mem.py` (`get_scores_ig`, used by `test_ig_iterations.py`).
  - current `main` `e24bafd3d22af2c59ac5a83e0a6581b89b5c05dd` (2026-05-23), `src/eap/attribute.py::get_scores_eap_ig`.
  Read only, not run.

## 1. The method

EAP (paper Eq. 1, p. 4): score(u→v) = (z′_u − z_u)ᵀ ∇_v L(s), "where ∇_v L(s) is the gradient of L with respect to
the *input* of v". EAP-IG replaces the gradient at the clean input by its average along the straight line from the
corrupted to the clean **input embeddings** (Sec. 3, p. 4):

> "The EAP-IG score of an edge (u, v) is  (z′_u − z_u) (1/m) Σ_{k=1}^{m} ∂L(z′ + (k/m)(z − z′)) / ∂z_v ." (Eq. 3)

> "where m is the number of steps used to approximate the integral, z is a sequence of token embeddings for one
> input, and z′ is the token embeddings of the distinct, baseline input." (Sec. 3, p. 4)

> "Previously, we ran M on string inputs (s or s′); here, we specify the inputs as token embeddings, as IG runs our
> model on a blend of two inputs, which is possible only in embedding (not string) space." (footnote 4, p. 4)

So, in our notation, with x the clean and x′ the corrupted prompt, e_u(·) a sender's output and ∂L/∂(in_v) the
gradient at the receiving input:

    score_m(u→v) = (e_u(x′) − e_u(x)) · (1/m) Σ_{k=1..m} ∂L/∂(in_v) evaluated on the run whose embedding is
                   z(x′) + (k/m)(z(x) − z(x′)),          averaged over pairs.

Only the embedding is blended; everything downstream runs normally on the blend. The activation difference is still
the one between the plain clean and plain corrupted runs. k runs 1..m, so the clean end (k = m) is included and the
corrupted end is not: "EAP-IG never calculates gradients using fully corrupted inputs" (App. D.1, p. 17).

**What the authors' code does (checked line by line).**
| Point | Paper-era `0edbdd72` | Current `main` `e24bafd` |
|---|---|---|
| Blended tensor | output of `hook_embed` (token embedding only; a comment shows `blocks.0.hook_resid_pre` was tried) | same (`InputNode`, `graph.py` l. 129) |
| Blend | `corr + (k/steps)·(clean − corr)`, `requires_grad = True`, replaces the hook output | same |
| Steps | `range(1, steps+1)`: k = 1..m, **as Eq. 3** | `range(0, steps)`: k = 0..m−1 (left sum: includes the fully corrupted point, never the clean one; changed in commit `13c0033`, 2025-02-23) |
| Activation difference | corrupted − clean, from two `inference_mode` runs (no blending) | same |
| Gradient | backward hooks at `hook_{q,k,v}_input`, `hook_mlp_in`, `blocks.{L−1}.hook_resid_post`; per step `einsum(diff, grad)` summed over batch, positions, d_model | same |
| Aggregation | scores summed over steps and items, then `/= total_steps`, `/= total_items` | same |
| Metric | `metric(..., mean=True, loss=True)`: −logit diff, **mean** over the batch, so scores carry an extra 1/batch factor (pure scale when batches are equal-sized) | same |
| KL | `kl_div(log p, log p_clean, log_target=True).mean(-1)`: KL(p_clean ‖ p), averaged (not summed) over the vocabulary, last token | same |
| q/k/v | edges end at a head's q/k/v *input*; no q_input→q edge | same |

Sign: both compute (corrupt − clean)·∇L with L = −M, so a positive score means patching the edge raises the loss.
Ours keeps eap.py's convention: L = logit difference, positive = patching raises the logit difference. Ranking uses
|score|, so this does not matter for circuits.

**Which tensor we blend: `blocks.0.hook_resid_pre`** (token + positional embedding). Justification: (i) the paper
blends "token embeddings"; in GPT-2 resid_pre = W_E[tokens] + W_pos[positions], and the positional part is identical
in x and x′ (same length, no padding; the adapter asserts length 15), so blending resid_pre equals blending
`hook_embed` and adding the shared positional embedding; (ii) resid_pre is already eap.py's embedding sender, so the
blended tensor and the sender whose difference we take are the same node, which makes the completeness test (4b)
exact; (iii) it works unchanged for InterpBench / TracrBench models (attention-only, no LayerNorm, learned or
categorical embeddings). We require `clean.shape == corrupt.shape` and fail otherwise (rotary models are fine: resid_pre then has no
positional term).

**Our k range: 1..m, as Eq. 3 and the paper-era code.** This is also what makes m = 1 equal EAP (test 4a). The blend
uses `torch.lerp(z′, z, k/m)`, which returns z exactly at k = m.

**Internal edges (ours only).** For q_input[h] → q[h] the EAP score is ∂L/∂q · (q(x′) − q(x)). Under IG we use the
step-averaged gradient at `attn.hook_q[h]` times the same difference. The paper's graph has no such edges (its 32,491
edges are exactly our addition edges); this is the natural extension and is covered by the definition test (4.1).

**Why the edge loop is paid once.** The score is linear in the gradient, so we accumulate Σ_k ∂L/∂(in_v) in place in
the backward hooks over the m steps, divide by m, and then run eap.py's existing per-edge loop once per batch.

## 2. Choices for our benchmark

| Choice | Value | Why |
|---|---|---|
| m | **5** (main); 1, 2, 3, 10, 50 as diagnostics | paper: "we select m = 5" (Sec. 3, p. 5); App. C: "even m = 3 steps would suffice, we use m = 5, to leave a margin for error" (p. 16) |
| k range | 1..m (right Riemann sum) | Eq. 3; current `main` differs (k = 0..m−1), recorded in results |
| Metric (main) | logit difference IO − S at the last position, per row (summed in backward, /n_pairs) | same as EAP, ACDC, CF Shapley here; paper: IOI uses logit diff (Sec. 4.1) |
| Metric (secondary) | **EAP-IG-KL**: KL(p_f(x) ‖ p_{blend}) at the last position, summed over the vocabulary | paper's EAP-IG-KL (Sec. 4.2, Fig. 3); ACDC's main metric; impossible for EAP (Sec. 3) |
| Data | adapter's 100 ABC validation pairs (scoring), 100 test pairs (faithfulness) | same as other methods. ABC corruption (IO, S1, S2 all replaced), deliberately not the paper's S2-only corruption |
| Graph | ACDC's q/k/v-split graph, 32,923 edges (32,491 addition + 432 internal) | identical to EAP; the paper's graph is our addition edges |
| Ranking / circuits | **top-n by \|score\|, every n, no pruning** (main). Greedy order (App. E) as a secondary faithfulness curve | below |
| Head / q/k/v-input circuits | same rules as ACDC and EAP: heads touched by a kept edge (`evaluation.components.component_of`); head inputs with a kept incoming edge (`run_acdc.acdc_head_inputs`) | identical scoring across methods |

**Top-n vs greedy.** The paper uses greedy search because "it produces more faithful circuits than sorting the edges
by absolute score and taking the top n edges" (Sec. 4.2, p. 6), then prunes parent- or childless nodes (p. 7). We
recommend top-n as the main result because (1) EAP in this repo uses top-n, so EAP vs EAP-IG then differs only in the
scores, which isolates the IG effect; (2) top-n circuits are nested, giving one ROC per method via `entry_ranks`;
(3) our faithfulness evaluator is node-level (resample-ablate q/k/v inputs and MLPs), not edge-level, so greedy's
benefit (no dangling edges) is partly absorbed by the node reading rule. Greedy is still cheap and benchmark-agnostic,
and its successive picks form a nested order too (step n+1 extends step n), so we add `greedy_order` and report its
faithfulness curve as a secondary line (for EAP as well). No pruning: pruning breaks nestedness and the ROC.

## 3. Code changes

`methods/eap/eap.py` (benchmark-agnostic):
- **Changed (flagged): `edge_attribution_scores(..., ig_steps: int = None)`.** New keyword, default None = current EAP
  code path, behaviour unchanged. With `ig_steps = m ≥ 1`, per batch:
  1. no-grad run on x′: cache sender outputs, q/k/v, and z′ = `blocks.0.hook_resid_pre`;
  2. no-grad run on x: the same, and z;
  3. for k = 1..m: run on x with resid_pre replaced by `lerp(z′, z, k/m).requires_grad_()`, backward of
     `metric_fn(logits, rows).sum()`, backward hooks add the gradients at receivers and q/k/v into float32
     accumulators (no per-step dict); `model.zero_grad`;
  4. divide accumulators by m; existing edge loop.
  Returns the same dict plus `"ig_steps"`; `n_forward += 2 + m`, `n_backward += m`.
- **Refactor (flagged, no behaviour change):** move the per-edge loop into `_scores_from(edges, diff, grad)`, used by
  both paths.
- New: `kl_to_clean_metric(clean_logits, position=-1)` → a `metric_fn` computing KL(p_clean ‖ p) per row from
  precomputed clean logits indexed by `pair_index`. Docstring: "KL from the clean model's next-token distribution;
  zero, with zero gradient, on the clean input."
- New: `greedy_order(edges, scores)` → edges in the order of App. E's greedy search (start from the final residual
  stream; a node joins when an edge out of it is picked; a head's q/k/v and an MLP's input join with the head / MLP
  output, ACDC's placeholder edges).

`benchmarks/ioi_gpt2_small/`:
- `run_eap.py` (being written for EAP): add `--ig-steps` and `--metric {logit_diff,kl}`; writes
  `results/eap_ig/scores_{metric}_m{m}.json`.
- `compare.py` (**changed**): add EAP-IG (logit diff) and EAP-IG-KL to ROC, faithfulness and cost; optional greedy
  curves.

## 4. Unit tests (`methods/eap/tests/test_eap_ig.py`)

Tiny TransformerLens models (1–2 layers, 2 heads, d_model 8, d_vocab 20, n_ctx 6), CPU, float64, unless stated.
Variants: with/without LayerNorm, attention-only and with MLPs (GELU), so the method is checked on the model types of
all three benchmarks. Metric: logit difference of two fixed tokens at the last position.

**4.1 Definition check (main correctness test).** For 20 random edges of every kind, compute Eq. 3 with an
independent implementation: for each k, run on the blend with a zero tensor δ added at the receiving input (or at q
for an internal edge), take `torch.autograd.grad(L, δ)`, average over k, dot with the activation difference from
separate clean / corrupted runs. Must equal `edge_attribution_scores(ig_steps=m)` for m ∈ {1, 3, 5}. Tolerance:
rel 1e-9, abs 1e-12. Checks the blend, the hooks, the averaging, the internal edges and the sign at once.
Quote: Eq. 3 above (Sec. 3, p. 4).

**4.2 (a) m = 1 is EAP.** `ig_steps=1` vs `ig_steps=None` on the same pairs: all 32,923-analogue scores equal, rel
1e-10 (different code paths: one blended forward at k/m = 1 vs. a plain clean forward). Also on GPT-2 small, 10
pairs, float32, CPU: rel 1e-4 of the max |score|.
> "note that at m = 1 step, EAP-IG is equivalent to EAP, which we plot as well." (App. C, p. 15)
Also asserts the authors' current `main` (k = 0..m−1) would *not* satisfy this: a test helper with k = 0 gives the
gradient at the corrupted input, which differs from EAP on the tiny model (documents why we use k = 1..m).

**4.3 (b) Completeness.** IG's integral, evaluated exactly, sums to the change in output; Eq. 2 approximates it.
> "IG resolves this issue by cumulating the gradients along the straight-line path from s′ to s." (Sec. 3, p. 4)
> "The IG score for an input token t is thus defined as the path integral of the gradients along the straight-line
> path from the baseline s′ to the input s" (Sec. 3, p. 4)
> "Sundararajan et al. (2017) recommends between 20 and 300 to approximate the integral within 5%." (App. C, p. 16)
- b1 (input attribution, independent of eap.py): on the tiny model, per-position IG attribution
  (z − z′)·(1/m)Σ_k ∂L/∂z at resid_pre; Σ over positions and features vs L(x) − L(x′). Error ≤ 1e-3·|ΔL| at
  m = 1000 and decreasing roughly like 1/m (err(200)/err(400) ∈ [1.5, 2.5]).
- b2 (our edges): the embedding feeds L only through its outgoing edges, and each receiver's input contains it as an
  added term, so Σ over all edges out of `blocks.0.hook_resid_pre` of score_m = −(the b1 sum) → L(x′) − L(x).
  Check |Σ − (L(x′) − L(x))| ≤ 1e-2·|ΔL| at m = 200, and that it equals the b1 sum to rel 1e-9 at every m.
  (For EAP, m = 1, this sum is only the first-order estimate; the test prints both.)

**4.4 (c) Zero gradient at the clean input (Figure 1).** Hand-set 1-layer model, no LayerNorm, ReLU MLP: the MLP
pre-activation is w·embedding, negative on the clean token (−1) and positive on the corrupted one (+2); attention
output zeroed. Then ∂L/∂mlp_in = 0 at x, so EAP's score for embedding → MLP0 is exactly 0 (assert |s| < 1e-12),
while the true patching effect L(x | do(edge = x′)) − L(x) is clearly nonzero. Assert EAP-IG (m = 5) is nonzero,
has the sign of the patching effect, and |EAP-IG − patch| ≤ 0.5·|patch| (here exact-ish: piecewise-linear path,
the m = 5 right sum misses at most one kink). Repeat with GELU (as in the figure) at pre-activation −4 vs +2:
|EAP| < 0.01·|patch|, EAP-IG within 30% of patch.
> "the flat derivative of the loss at z indicates near-zero importance, but changes in e’s activation clearly cause
> changes in the loss." (Fig. 1 caption, p. 2)
> "Sundararajan et al. note that if of one of the model’s internal activations has a zero gradient at s, that
> activation will not contribute to the attribution, even if the activation has a non-zero gradient at s′, and the
> difference in activations is significant" (Sec. 3, p. 4)

**4.5 (d) KL usable with EAP-IG, not with EAP.** With `kl_to_clean_metric`: EAP scores all |s| < 1e-10 (float64)
and the gradient at every receiver is ≤ 1e-10; EAP-IG-KL (m = 5) has max |s| > 1e-3 and the k = m step contributes
zero (check via ig_steps=1 giving all zeros). Also: EAP-IG-KL ranks the top-3 edges of the tiny model's true
single-edge KL patching effect in its own top-6.
> "However, EAP estimates the effect of patching using gradient of the metric when the unpatched model is run on the
> clean input; in this case, the KL-divergence (and its gradient) will be zero. EAP-IG uses blended inputs, for which
> the gradient is non-zero." (Sec. 3, p. 5)

**4.6 (e) Convergence in m.** Tiny model: score_m converges to the integral; ‖s_5 − s_50‖ / ‖s_50‖ reported,
‖s_m − s_400‖ decreasing in m for m ∈ {2, 5, 10, 50}, ‖s_200 − s_400‖/‖s_400‖ < 1e-2. GPT-2 small (slow): see 4.8.
> "Our results (Figure 7) indicate that few steps are needed to attain high faithfulness." (App. C, p. 16)
> "All circuits found with m > 2 have similar, high, faithfulness across tasks." (App. C, p. 16)
Note: the paper's claim is about faithfulness, not score accuracy ("for the purposes of EAP-IG, an accurate
approximation is not very important", App. C, p. 16), so the tiny-model check is about the integral and the IOI
check is about rankings.

**4.7 (f) Batch invariance and null edges.** ig_steps = 5: scores identical (rel 1e-10) for batch sizes 1, 3, all;
corrupt = clean gives all zeros; zeroing a head's W_O zeros its outgoing edges; zeroing W_Q, b_Q zeros its internal q
edge; `requires_grad=False` on all parameters gives the same scores (the blend carries the gradient).

**4.8 (g) Agreement with the authors' code.** Skipped unless CUDA is available and the repo is importable (their code
allocates on `'cuda'` and tokenizes strings). Tiny model with GPT-2's tokenizer (`tokenizer_name="gpt2"`, d_vocab
50257), our tokens = `model.to_tokens(strings)` (BOS prepended, as theirs), float64. Their metric returns the
**sum** over the batch (so no extra 1/batch factor). Map their (src node, dst q/k/v/mlp/logits) matrix to our addition
edges (their `input` = `hook_embed`, same difference as our resid_pre). Expected:
- paper-era `0edbdd72` (`attribute_mem.attribute(..., integrated_gradients=m)`) == ours, `ig_steps=m`, rel 1e-8;
- current `main` `e24bafd` (`attribute(method='EAP-IG-inputs', ig_steps=m)`) == ours with the private
  `_alphas=[k/m for k in 0..m−1]`, rel 1e-8 (and ≠ ours with k = 1..m: documents the change).
Internal edges are not compared (they have none).

**4.9 (h) IOI on GPT-2 small (slow, `-m slow`).** 100 validation pairs, ABC corruption. Qualitative only: the paper
uses an S2-only corruption, 1000 prompts and greedy+pruned circuits. Assertions are limited to what follows from the
math; the paper-level claims are reported in the output with the quote next to them.
- h1 completeness (assert): Σ of embedding-edge scores at m = 50 within 3% of mean L(x′) − L(x).
- h2 convergence (assert): m = 5 vs m = 50, Spearman over all edges ≥ 0.95 and top-200 overlap ≥ 0.8 (thresholds to
  be calibrated once and frozen). Report m = 2, 3, 10 too (App. C: "At m = 2 steps EAP-IG ... mimics EAP's spike in
  faithfulness on the IOI task", p. 16).
- h3 correlation with activation patching (report; soft assert r_IG > r_EAP): true single-edge patching effect for
  the top-300 edges by |EAP-IG| ∪ top-300 by |EAP| ∪ 300 random edges (≈ 900 forward passes); Pearson r with EAP-IG
  and with EAP.
  > "the Pearson correlation between activation patching scores and EAP-IG scores is consistently high (above 0.8),
  > while the correlation of activation patching and EAP is always lower" (Sec. 4.4, p. 7)
- h4 overlap with Wang et al. (report): head-level and edge-level ROC AUC, EAP-IG vs EAP.
  > "On IOI, results for edge precision / recall are similar for EAP and EAP-IG. For node precision / recall, EAP-IG
  > initially does better, though it slips slightly when recall grows high." (App. B, p. 15)
- h5 faithfulness (report): ld_recovered of top-n circuits on the test pairs, EAP-IG vs EAP vs EAP-IG-KL.
  > "On IOI, EAP and EAP-IG are much less faithful than activation patching (though notably only with logit diff, not
  > KL divergence). The activation patching circuit quickly achieves faithfulness above 0.8, while EAP and EAP-IG
  > circuits plateau at 0.6." (Sec. 4.3, p. 7)
  > "EAP-IG circuits’ faithfulness equals or surpasses EAP circuits'." (Fig. 3 caption, p. 6)
  > "the smallest EAP circuit for IOI that contains at least 90% of the manually-found IOI circuit’s nodes achieves
  > 0% faithfulness." (App. G, p. 20)

## 5. Outputs and cost

`results/eap_ig/scores_{logit_diff,kl}_m5.json`: every edge in ACDC's format with its signed score, m, the k range
("1..m"), n_pairs, n_forward, n_backward, wall time, device. Diagnostics: `scores_logit_diff_m{1,2,3,10,50}.json`.

`compare.py` adds, for EAP-IG and EAP-IG-KL:
- ROC + pessimistic AUC at heads (26/144), q/k/v inputs (74/432), ACDC edges (1,041/32,923) and nodes, sweeping n;
- faithfulness on the 100 test pairs for top-n circuits (heads + MLPs; q/k/v inputs + MLPs), logit difference
  recovered and KL. Note: our `ld_recovered` floor is "every q/k/v input and MLP ablated", not the paper's b′ (model on
  x′; Sec. 4.2, p. 7, "(m − b′ )/(b − b′ )"); report b′-normalized values too, since the embedding → final residual edge
  stays clean in our floor;
- cost row: passes and wall time.

Passes per batch: EAP 2 forward + 1 backward; EAP-IG 2 + m forward, m backward (m = 5: 7 F, 5 B), plus the same
single edge loop. Memory: as EAP (gradient accumulators at 36 q/k/v inputs, 12 MLP inputs, resid_post and q/k/v:
≈ 2 GB fp32 at 100 pairs × 15 tokens) plus one backward graph at a time; no per-step caches.
- Mac MPS (fp32, batch 25, 4 batches): passes ≈ 20 F + 20 B at ~0.1–0.3 s each → ~5–10 s; the Python edge loop
  (32,923 edges × 4 batches) dominates and is unchanged from EAP. m = 50 diagnostic: ~1 min of passes. h3 patching:
  ~900 forward passes, ~2–4 min.
- H100 (batch 100, one batch): passes < 1 s; total time is the edge loop (seconds). Float64 tests run on CPU (MPS has
  no float64).

## 6. Open questions / risks

1. **k range.** We follow Eq. 3 and the paper-era code (k = 1..m); current `main` uses k = 0..m−1. Rankings may
   differ at small m; we can run both once as a diagnostic (private `_alphas`), but report k = 1..m.
2. **Corruption.** ABC (all names replaced) moves the input much further than S2-only; IG paths are longer and
   EAP's linearization worse, so EAP vs EAP-IG gaps may be larger or smaller than in Fig. 3. Not comparable to the
   paper's numbers.
3. **Node-level faithfulness.** The paper ablates edges; our evaluator ablates q/k/v inputs and MLPs. An edge-level
   evaluator (patch each receiver input with Σ kept clean + Σ unkept corrupted sender outputs) would match the paper
   and help judge greedy vs top-n; out of scope here, worth adding for all edge methods.
4. **Head reading rule.** "Touched by a kept edge" counts heads with only incoming kept edges (no path to logits);
   the paper would prune them. Same rule as ACDC/EAP here, so comparisons stay fair; greedy avoids this.
5. **Internal edges** are our extension (not in the paper); their IG scores use gradients at q/k/v under blended
   embeddings. Covered by test 4.1, but no paper reference to compare to.
6. **KL scale.** The authors average KL over the vocabulary (÷ 50,257); we sum (true KL). Scale only.
7. **Blend point** for models whose clean and corrupted prompts differ in length or padding: unsupported (asserted).
8. **Thresholds** in h2/h3 are guesses; calibrate once on the first run and freeze, recording the values.
