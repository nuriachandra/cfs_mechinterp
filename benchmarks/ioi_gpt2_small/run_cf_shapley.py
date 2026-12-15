#!/usr/bin/env python
"""Run Monte Carlo CF Shapley (methods/cf_shapley) on IOI in GPT-2 small, with logit difference as the outcome, and
score the heads against Wang et al.'s 26-head circuit.

Writes <out-dir>/cf_shapley_m{n_samples}.json and cf_shapley_m{n_samples}_deltas.npy.
Usage: run_cf_shapley.py [--n-samples 10] [--n-pairs 100] [--device mps] [--row-batch 256]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
from benchmarks.ioi_gpt2_small import ioi_gpt2_small as ioi  # noqa: E402
from evaluation.metrics import node_auroc  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-samples", type=int, default=10, help="Monte Carlo samples per component per pair")
    p.add_argument("--n-pairs", type=int, default=ioi.N_EXAMPLES, help="validation prompts used (ACDC: 100)")
    p.add_argument("--device", default=ioi.default_device())
    p.add_argument("--row-batch", type=int, default=256, help="patched sequences per forward pass")
    p.add_argument("--pair-batch", type=int, default=10, help="pairs per chunk; one progress line per chunk")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    a = p.parse_args()

    t.set_grad_enabled(False)
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.join(a.out_dir, f"cf_shapley_m{a.n_samples}")

    model = ioi.load_model(a.device)
    data = ioi.get_data("validation")
    clean, corrupt = data.clean[:a.n_pairs].to(a.device), data.corrupt[:a.n_pairs].to(a.device)
    io, s = data.io[:a.n_pairs], data.s[:a.n_pairs]
    ld_clean = cf_shapley.logit_diff(model(clean), io.to(a.device), s.to(a.device)).mean().item()
    ld_corrupt_input = cf_shapley.logit_diff(model(corrupt), io.to(a.device), s.to(a.device)).mean().item()
    print(f"model logit difference: clean prompts {ld_clean:.3f}, corrupted prompts {ld_corrupt_input:.3f}")

    r = cf_shapley.compute_monte_carlo(model, clean, corrupt, True, n_samples=a.n_samples, pair_batch=a.pair_batch,
                                       row_batch=a.row_batch, n_bootstrap=a.n_bootstrap, seed=a.seed,
                                       nte_fn=cf_shapley.logit_diff_nte_fn(io, s))
    np.save(stem + "_deltas.npy", r["deltas"])

    # Score heads only: Wang et al.'s circuit is stated over the 144 heads (MLPs were not studied).
    labels, phi = r["players"], r["phi"]
    gt = ioi.ground_truth_heads()
    heads = [i for i, lab in enumerate(labels) if not lab.startswith("MLP")]
    head_scores = np.abs(phi[heads])
    positives = np.array([labels[i] in gt for i in heads])
    order = [heads[j] for j in np.argsort(-head_scores)]
    top_k = {labels[i] for i in order[:len(gt)]}
    class_of = {lab: cls for cls, labs in ioi.GROUND_TRUTH.items() for lab in labs}
    rank = {labels[i]: k + 1 for k, i in enumerate(order)}

    lo, hi = r["phi_ci95"]
    res = {
        "outcome": "logit difference (IO - S) at the last position; NTE = LD(clean) - LD(patched)",
        "n_pairs": r["n_pairs"], "n_samples": a.n_samples, "n_passes": r["n_passes"], "runtime_s": r["runtime_s"],
        "device": a.device, "model_logit_diff_clean": ld_clean, "model_logit_diff_corrupt_input": ld_corrupt_input,
        "v_all": r["v_all"], "players": labels, "phi": phi.tolist(), "phi_ci95": [lo.tolist(), hi.tolist()],
        "se_tot": r["se_tot"].tolist(), "se_mc": r["se_mc"].tolist(), "delta_var": r["delta_var"].tolist(),
        "head_auroc": node_auroc(head_scores, positives),
        "top_26_heads": sorted(top_k), "top_26_overlap_with_gt": len(top_k & gt),
        "gt_rank_by_class": {cls: {lab: rank[lab] for lab in labs} for cls, labs in ioi.GROUND_TRUTH.items()},
    }
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)

    print(f"\n{r['n_pairs']} pairs, {a.n_samples} samples per component, {r['n_passes']} passes, {r['runtime_s']} s")
    print(f"v(all) = {r['v_all']:.3f} (NTE of patching every head and MLP); sum of phi = {phi.sum():.3f}")
    print("\nTop 30 heads by |phi|:")
    for k, i in enumerate(order[:30]):
        print(f"  {k + 1:3d} {labels[i]:7s} {class_of.get(labels[i], ''):18s} phi = {phi[i]: .3f} "
              f"[{lo[i]: .3f}, {hi[i]: .3f}]  se_mc = {r['se_mc'][i]:.3f}")
    print("\nRank of each ground-truth head (of 144):")
    for cls, ranks in res["gt_rank_by_class"].items():
        print(f"  {cls:18s} " + ", ".join(f"{lab} #{k}" for lab, k in ranks.items()))
    print("\nMLPs: " + ", ".join(f"{labels[i]} {phi[i]:.3f}" for i in range(len(labels)) if labels[i].startswith("MLP")))
    print(f"\nhead AUROC (|phi|, 26 positives of 144) = {res['head_auroc']:.3f}; "
          f"top-26 overlap with ground truth = {res['top_26_overlap_with_gt']}/26")
    print("wrote", stem + ".json")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"total {time.time() - t0:.0f} s")
