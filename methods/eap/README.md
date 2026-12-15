# EAP (Edge Attribution Patching)

Reimplementation of Syed, Rager & Conmy (2023), arXiv 2310.10348, for any TransformerLens model.

- `eap.py`: `edge_list(model)` (ACDC's q/k/v-split graph: 32,923 edges on GPT-2 small),
  `edge_attribution_scores(model, clean, corrupt, metric_fn)` (Eq. 2 for every edge, averaged over pairs; 2 forward
  and 1 backward pass per batch), `top_k`, `entry_ranks` (the circuits of every k).
- `tests/`: edge set equals ACDC's; first-order Taylor check against an independent single-edge patching; exact
  equality with activation patching where the metric is linear; null edges; batch invariance; agreement with the
  authors' code (set `EAP_AUTHORS_REPO` to a checkout of github.com/Aaquib111/edge-attribution-patching at 7124ef8).
  Their code skips two kinds of real edges (embedding -> layer-0 q/k/v, last MLP -> final residual stream); we keep them.
- `PLAN.md`: the design, with quotes from the paper. `EAP_IG_PLAN.md`: plan for EAP with integrated gradients.

To run on a benchmark, give it the benchmark's model, clean/corrupt token tensors and a per-prompt metric, as
`benchmarks/ioi_gpt2_small/run_eap.py` does for IOI. Heads and q/k/v inputs are read off the top-k edges with
`evaluation.components.component_of` / `head_input_of`, the same head-level reading used for ACDC.
