# IOI on GPT-2 small: CF Shapley vs the Wang et al. circuit, compared the way ACDC did

Status: **first CF Shapley runs implemented**: whole heads (`run_cf_shapley.py`) and q/k/v-split heads
(`run_cf_shapley_qkv.py`), 10 samples per component to check the pipeline. Not yet built: running ACDC through this
adapter, `compare.py`. This file records what Wang et al. (2023) and Conmy et al. (2023, ACDC)
did, what ACDC's comparison against Wang's circuit consists of exactly, and what we need to build so that ACDC,
CF Shapley and future methods are all scored on the same prompts against the same ground truth.

Sources read:
- Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*,
  arXiv:2211.00593. Code: github.com/redwoodresearch/Easy-Transformer.
- Conmy et al., *Towards Automated Circuit Discovery for Mechanistic Interpretability*, arXiv:2304.14997 (NeurIPS
  2023). Code: github.com/ArthurConmy/Automatic-Circuit-Discovery (MIT licence). File references below
  (`acdc/ioi/utils.py` etc.) are to that repository.

---

## 1. The task and the circuit (Wang et al.)

**Task.** Indirect object identification: "When Mary and John went to the store, John gave a drink to" should be
completed with " Mary". The first clause introduces the indirect object (IO, Mary) and the subject (S, John); the
subject appears again (S2) in the main clause. Prompts come from 15 templates with random single-token names.

**Metric.** Logit difference at the final position, logit(IO) − logit(S). GPT-2 small has a mean of 3.56 over
100,000 prompts.

**Corrupted distribution, p_ABC.** The same templates with three unrelated random names in place of IO, S1 and S2,
so no name is a plausible answer. Wang et al. knock out components by **mean** ablation over p_ABC, computed per
template.

**Circuit.** 26 attention heads in 7 classes (Fig. 2 of the paper; the parenthesised heads in the figure are
included). The same list is `IOI_CIRCUIT` in ACDC's `acdc/ioi/utils.py`, asserted there to have 26 heads:

| Class | Heads (layer.head) |
|---|---|
| Name Mover | 9.9, 10.0, 9.6 |
| Backup Name Mover | 10.10, 10.6, 10.2, 10.1, 11.2, 9.7, 9.0, 11.9 |
| Negative Name Mover | 10.7, 11.10 |
| S-Inhibition | 7.3, 7.9, 8.6, 8.10 |
| Induction | 5.5, 5.8, 5.9, 6.9 |
| Duplicate Token | 0.1, 0.10, 3.0 |
| Previous Token | 2.2, 4.11 |

**MLPs were not studied.** "We do not intervene on MLPs, layer norms, or embedding matrices" (Sec. 3). Knocking
out all MLPs after the first layer breaks the task (App. J), so MLPs matter, but they are not part of the stated
circuit.

---

## 2. How ACDC compared against Wang's circuit

**Data** (`get_all_ioi_things` in `acdc/ioi/utils.py`; `notebooks/roc_plot_generator.py` uses `num_examples=100`):
- `IOIDataset(prompt_type="ABBA", N=200, nb_templates=1, seed=0)`: 200 prompts from a single template,
  "When John and Mary went to the store, Mary gave a bottle of milk to", no BOS token, 16 tokens. The last token
  (the answer) is dropped, so model inputs are 15 tokens.
- The first 100 prompts are the validation set used for discovery; the other 100 are the test set.
- Corrupted inputs: the same prompts with IO, S and S1 each replaced by a random name
  (`gen_flipped_prompts` three times, seeds 1–3). Prompt i is paired with its own corrupted version.

**Intervention.** Interchange ("corrupted activations", called random ablation in their tables): an ablated part of
the graph takes its value from the paired corrupted prompt. This is our resample patching. Zero ablation is
reported as a secondary setting.

**Metric optimised.** Main: KL divergence between the full model's and the patched model's next-token
distribution **at the last position only** (`last_seq_element_only=True`). Secondary: logit difference (IO − S).

**Ground truth.** `get_ioi_true_edges`: the 26 heads, with edges by class, split by the query, key and value input
of each head (e.g. S-Inhibition → Name Mover queries; Previous Token → Induction keys and values). Edges "from the
input" and "to the output" are routed through **all 12 MLPs** and the embedding. 1041 edges in total.

**Evaluation.** Circuit discovery as binary classification:
- **Edge level**: each edge in the graph is in or out of the ground truth.
- **Node level** (App. E.3; `get_node_stats` and `filter_nodes` in `acdc/acdc_utils.py`): a node is present if any
  present edge touches it. Each head has **7 nodes**: `attn.hook_q/k/v`, plus `hook_q/k/v` (what `filter_nodes`
  renames `hook_q_input` etc. to, without `.attn.`, so they stay separate nodes), plus `attn.hook_result`. With the
  12 MLP outputs, the embedding and the final residual stream: **1022 nodes, 196 positive** (26 × 7 + 12 + 2).
  The released points confirm the denominators: every node TPR is a multiple of 1/196 and every FPR of 1/826.
  All 12 MLPs are ground-truth **positives**, and every node of a circuit head is positive, even for paths with no
  head-to-head edge (e.g. induction heads' queries, which keep their MLP in-edges). So at node level the ground
  truth is whole heads plus MLPs.
- Each method is run over a sweep of thresholds; each run gives one (FPR, TPR) point. ACDC keeps the Pareto-optimal
  points and reports the area under the pessimistic staircase through them (`pessimistic_auc` in
  `acdc/acdc_graphics.py`, used in `notebooks/make_plotly_plots.py`).

**Reported IOI AUCs** (Table 2, corrupted activations, trained model):

| Metric | ACDC (edges) | HISP (edges) | SP (edges) | ACDC (nodes) | HISP (nodes) | SP (nodes) |
|---|---|---|---|---|---|---|
| KL | 0.869 | 0.789 | 0.823 | 0.880 | 0.668 | 0.842 |
| Logit difference | 0.589 | 0.836 | 0.707 | 0.777 | 0.728 | 0.797 |

**Already checked here.** The repo releases ACDC's per-threshold points
(`experiments/results/plots_data/acdc-ioi-{kl_div,logit_diff}-False-0.json`, keys `node_fpr`, `node_tpr`,
`edge_fpr`, `edge_tpr`). Applying their Pareto filter and pessimistic AUC to these files reproduces the ACDC
column exactly: 0.869 / 0.880 (KL) and 0.589 / 0.777 (logit difference). So ACDC's ROC curves can be drawn next to
ours without rerunning ACDC, as long as we score in the same node universe.

Note: `evaluation/metrics.py`'s `pessimistic_auc` (from the InterpBench authors) fails on these points (its
monotonicity pass asserts). Use ACDC's Pareto filter followed by their `pessimistic_auc` for ACDC's points.

---

## 3. Running CF Shapley on this task

**Mapping**, the same as for InterpBench except where marked:

| Paper object | Here |
|---|---|
| unit u, baseline u′ | validation prompt i and its ABC-corrupted version i (paired by index, as ACDC does; **not** independent draws, unlike pseudocode.md 6.3) |
| players | the 144 heads (`blocks.L.attn.hook_result[:, :, h]`) and the 12 MLPs (`blocks.L.hook_mlp_out`): n = 156 |
| Y | the network output **at the last position** |
| NTE | **chosen: logit difference.** LD(f(x)) − LD(f_{Z(x′)}(x)), with LD = logit[IO] − logit[S] at the last position, using the clean prompt's IO and S tokens (`logit_diff_nte_fn`). Signed. Raw logits are fine here because a constant shift of all logits cancels in the difference. KL at the last position (ACDC's main metric) is not used. |

**Method.** n = 156, so exact enumeration (2^156 coalitions) is impossible; use `compute_monte_carlo`. Cost per
pair: 2 · 156 · m + 1 patched forward passes. With ACDC's 100 validation prompts and m = 100 samples per
component: 3,120,100 patched forward passes of GPT-2 small on 15 tokens.

Measured on this machine (2026-12-08; current `RowPatcher`, KL over all positions, random 15-token inputs):

| Device | Best row_batch | Time per patched pass | 100 pairs, m = 100 |
|---|---|---|---|
| Apple GPU (MPS) | 256 | 2.2 ms | about 1.9 h |
| CPU | 256 | 6.9 ms | about 6.0 h |

row_batch 1024 runs out of memory on MPS: the KL is computed over the full 50,257-token vocabulary at every
position. Both NTEs (KL and logit difference) can be computed from the same patched forward passes, so running both
costs about the same as running one. Computing the output only at the last position should cut both time and memory;
not yet measured.

**Code changes needed in `methods/cf_shapley/`:**
1. **A task-specific NTE.** `nte` currently averages over every position after the first and uses KL or the
   regression output. IOI needs the last position only, and the logit-difference version needs each prompt's IO
   and S token ids. Proposal: `compute` and `compute_monte_carlo` take an optional `nte_fn(patched, clean, rows)`,
   where `rows` are the pair indices of the batch rows. The default stays the current `nte`, and the benchmark
   adapter supplies the IOI versions. This keeps `methods/` benchmark-agnostic.
2. **The full-patch sanity check.** `check_full_patch` patches `hook_embed` and `hook_pos_embed`. GPT-2 in
   TransformerLens has both, so it should work, but it needs testing.
3. Nothing else: `RowPatcher` already patches per row, and `get_players` already gives 144 heads and 12 MLPs for
   GPT-2's config.

---

## 4. The comparisons to produce

**Granularity: what each work treats as a unit.**
- *An attention head reads its input through three separate paths*: the query (what the head looks for, at the
  position it writes to), the key (what each earlier position offers to be matched against) and the value (what
  gets copied from the positions it attends to). It writes one output.
- *Wang et al.* state the circuit as 26 whole heads, but the edges in their Fig. 2 say which path is used, e.g.
  S-Inhibition heads write into the Name Movers' **queries**, while Previous Token heads feed the Induction heads'
  **keys and values**. Their path patching targets these paths ("h → Name Mover Heads' queries", Sec. 3.2). Their
  units are also (head, token position) pairs: "26 attention heads–1.1% of the total number of (head, token
  position) pairs".
- *ACDC* splits every head's input into separate q, k and v nodes, and its graph has an edge from each earlier
  output to each of these inputs. Its edge ground truth (`get_ioi_true_edges`) is written at that level; its node
  ROC counts 7 nodes per head, but at node level every node of a circuit head is positive (section 2). It ignores
  token positions.
- *Our CF Shapley node game* has one player per head (its output) and one per MLP. It can say whether a head
  matters, not through which input path.
- *For a shared ground truth*, the level every method can be scored at is **whole heads**: Wang's 26 out of 144.
  ACDC's output converts to heads (a head is in ACDC's circuit if any of its q, k, v or output nodes is). Finer
  levels (q/k/v nodes, edges) can only score methods that work at that level.

**A. Node level, in ACDC's node universe (direct comparison with Table 2 and ACDC's released curves).**
- Ground-truth node set: built with ACDC's own `get_ioi_true_edges` and `filter_nodes`, run once, so the universe
  (1022) and positives (196) match theirs exactly.
- Our scores are per head and per MLP. A head's |ϕ| is assigned to all 7 of its nodes; an MLP's |ϕ| to its output
  node; the embedding and the output are always included.
- Sweep a threshold over |ϕ|, compute (node FPR, node TPR) at each, then ACDC's Pareto filter and pessimistic AUC.
- Because the node-level ground truth is whole heads (section 2), the head game is scored **exactly** in ACDC's
  node set; no q/k/v split is needed for this comparison.

**B. Head level against Wang's 26 heads (the cleanest comparison with Wang).**
- Universe: the 144 heads; positives: the 26. MLPs excluded (Wang did not study them).
- AUROC of |ϕ| (`evaluation.metrics.node_auroc`), and whether the top 26 by |ϕ| match.
- Also per class: which classes CF Shapley recovers. ACDC reports that it misses the Negative Name Movers when
  optimising logit difference and finds them only at very low thresholds with KL (App. F.3). With the signed
  logit-difference NTE, the Negative Name Movers should get large *negative* ϕ, so ranking by |ϕ| can find them.
- ACDC has no head-level curves in its released data. Putting ACDC on this plot needs a rerun of ACDC.

**C. Edge level (ACDC's headline AUC 0.869): not possible yet.** It needs the edge game (pseudocode.md section 4,
designed but not implemented) on GPT-2's q/k/v-split graph, which has "more than an order of magnitude more"
edges than the circuit's 1041 (ACDC Sec. 4.1).

**The q/k/v-split game.** Plan in [QKV_PLAN.md](QKV_PLAN.md); implemented in `run_cf_shapley_qkv.py` (see the
plan's status section for what was built and what was dropped). It does not improve
comparison A (see above); its value is saying which input path of a head matters, a stricter path-level check, and
a step toward the edge game.

**Reported for every run.** ϕ with bootstrap CI and `se_mc`, `delta_var`, the AUCs above, and the test-set KL and
logit difference of the circuit made of the top-k components, for comparison with ACDC's test metrics.

---

## 5. Files

| File | Contents |
|---|---|
| `ioi_gpt2_small.py` | **done**: load GPT-2 small (`use_attn_result=True`), ACDC's dataset (validation and test prompts, paired ABC prompts, IO and S token ids), the 26-head ground truth (the logit-difference NTE is `cf_shapley.logit_diff_nte_fn`, given the IO and S tokens). To add: ACDC's node universe |
| `run_cf_shapley.py` | **done**: `compute_monte_carlo` with the logit-difference NTE; head-level AUROC and ranks of the 26 heads; writes `results/cf_shapley_m{m}.json` |
| `run_cf_shapley_qkv.py` | **done**: the same with each head split into q, k, v players (`cf_shapley.get_qkv_players`); path-level AUROC against `qkv_ground_truth` (74 of 432 head inputs) and head-level AUROC of \|ϕ_q\|+\|ϕ_k\|+\|ϕ_v\|; writes `results/cf_shapley_qkv_m{m}.json` |
| `compare.py` | comparisons A and B; plot our ROC with ACDC's released points |
| `tests/` | **done**: 26-head ground truth; data shape and pairing; GPT-2 solves the clean prompts and not the corrupted ones; NTE is 0 for no components and matches plain hooks for all components. To add: recomputing ACDC's AUCs from the released json |

**One adapter for all methods.** `ioi_gpt2_small.py` owns the prompts, the corrupted pairs, the ground truth and
the scoring, and every method (ACDC, CF Shapley, later ones) is run through it, the same way `interpbench.py` serves
both ACDC and CF Shapley today.

**ACDC's code is already installed.** The `interpbench` conda env has an `acdc` package (used by InterpBench's ACDC
runs). It contains `acdc/ioi/ioi_dataset.py`, `get_all_ioi_things`, `IOI_CIRCUIT` (identical to the paper
repository's) and `get_ioi_true_edges` (differences from the paper repository look like reformatting only; a test
should confirm the prompts and edges match). So:
- the adapter imports the dataset and ground truth from the installed `acdc`, so the prompts and circuit are ACDC's
  exactly;
- `run_acdc.py` runs ACDC itself on the same prompts, over a threshold sweep, so ACDC's results can be scored at
  every granularity we use, not only the two AUCs it published;
- the paper repository's released ROC points (four json files, MIT licence) are copied into this folder as a
  reference, to check that our ACDC run reproduces Table 2.

The paper repository itself is not needed as a dependency: it pins `torch<2.0` and `transformer-lens==1.6.1`,
which conflict with this env (torch 2.3.1, transformer-lens 1.19).

---

## 6. Decisions needed

1. **Budget:** number of pairs (ACDC used 100) and samples per component m (timings in section 3).
2. **Shared ground-truth granularity** (section 4): heads only, or also ACDC's q/k/v-split nodes and edges.
3. **Whether to build the q/k/v-split game** ([QKV_PLAN.md](QKV_PLAN.md)). Not needed for ACDC's node AUC.
