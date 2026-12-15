#!/usr/bin/env python
"""Run Monte Carlo CF Shapley on IOI in GPT-2 small with each head split into its query, key and value inputs
(432 q/k/v players + 12 MLPs), with logit difference as the outcome. Scored two ways:
  path level   which head inputs matter: 74 positives of 432, the q/k/v inputs Wang et al.'s circuit routes
               information through, as ACDC encodes it (ioi.qkv_ground_truth)
  head level   |phi_q| + |phi_k| + |phi_v| per head against Wang et al.'s 26 heads (of 144)

Writes <out-dir>/cf_shapley_qkv_m{n_samples}.json and cf_shapley_qkv_m{n_samples}_deltas.npy.
Usage: run_cf_shapley_qkv.py [--n-samples 10] [--n-pairs 100] [--device mps] [--row-batch 256]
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
    stem = os.path.join(a.out_dir, f"cf_shapley_qkv_m{a.n_samples}")

    model = ioi.load_model(a.device)
    path_gt = ioi.qkv_ground_truth(model)
    model.set_use_attn_result(False)                    # q/k/v players do not patch head outputs; saves memory
    data = ioi.get_data("validation")
    clean, corrupt = data.clean[:a.n_pairs].to(a.device), data.corrupt[:a.n_pairs].to(a.device)
    io, s = data.io[:a.n_pairs], data.s[:a.n_pairs]

    r = cf_shapley.compute_monte_carlo(model, clean, corrupt, True, n_samples=a.n_samples, pair_batch=a.pair_batch,
                                       row_batch=a.row_batch, n_bootstrap=a.n_bootstrap, seed=a.seed,
                                       nte_fn=cf_shapley.logit_diff_nte_fn(io, s),
                                       players=cf_shapley.get_qkv_players(model))
    np.save(stem + "_deltas.npy", r["deltas"])
    labels, phi = r["players"], r["phi"]
    lo, hi = r["phi_ci95"]

    # Path level: every q/k/v input, scored by |phi|.
    inputs = [i for i, lab in enumerate(labels) if not lab.startswith("MLP")]
    input_scores = np.abs(phi[inputs])
    input_order = [inputs[j] for j in np.argsort(-input_scores)]
    input_rank = {labels[i]: k + 1 for k, i in enumerate(input_order)}
    top_paths = {labels[i] for i in input_order[:len(path_gt)]}

    # Head level: |phi_q| + |phi_k| + |phi_v|.
    heads = sorted({labels[i].split(".")[0] for i in inputs}, key=lambda h: [int(v) for v in h[1:].split("H")])
    phi_of = dict(zip(labels, phi))
    head_scores = np.array([sum(abs(phi_of[f"{h}.{c}"]) for c in "qkv") for h in heads])
    head_gt = ioi.ground_truth_heads()
    head_order = [heads[j] for j in np.argsort(-head_scores)]
    head_rank = {h: k + 1 for k, h in enumerate(head_order)}
    top_heads = set(head_order[:len(head_gt)])

    # Agreement with the whole-head game run with the same number of samples, if it exists.
    head_game = None
    head_file = os.path.join(a.out_dir, f"cf_shapley_m{a.n_samples}.json")
    if os.path.exists(head_file):
        with open(head_file) as f:
            hg = json.load(f)
        hg_phi = dict(zip(hg["players"], hg["phi"]))
        qkv_sum = np.array([sum(phi_of[f"{h}.{c}"] for c in "qkv") for h in heads])
        head_game = {"file": os.path.basename(head_file),
                     "corr_phi_head_vs_sum_qkv": float(np.corrcoef([hg_phi[h] for h in heads], qkv_sum)[0, 1])}

    res = {
        "outcome": "logit difference (IO - S) at the last position; NTE = LD(clean) - LD(patched)",
        "players": labels, "n_pairs": r["n_pairs"], "n_samples": a.n_samples, "n_passes": r["n_passes"],
        "runtime_s": r["runtime_s"], "device": a.device, "v_all": r["v_all"],
        "phi": phi.tolist(), "phi_ci95": [lo.tolist(), hi.tolist()], "se_tot": r["se_tot"].tolist(),
        "se_mc": r["se_mc"].tolist(), "delta_var": r["delta_var"].tolist(),
        "path_auroc": node_auroc(input_scores, np.array([labels[i] in path_gt for i in inputs])),
        "path_ground_truth": sorted(path_gt),
        f"top_{len(path_gt)}_path_overlap": len(top_paths & path_gt),
        "head_auroc": node_auroc(head_scores, np.array([h in head_gt for h in heads])),
        "top_26_head_overlap": len(top_heads & head_gt),
        "gt_heads": {cls: {h: {"head_rank": head_rank[h],
                               **{c: {"phi": float(phi_of[f"{h}.{c}"]), "rank": input_rank[f"{h}.{c}"],
                                      "in_path_gt": f"{h}.{c}" in path_gt} for c in "qkv"}}
                           for h in hs} for cls, hs in ioi.GROUND_TRUTH.items()},
        "head_game": head_game,
    }
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)

    print(f"\n{r['n_pairs']} pairs, {a.n_samples} samples per component, {r['n_passes']} passes, {r['runtime_s']} s")
    print(f"v(all) = {r['v_all']:.3f}; sum of phi = {phi.sum():.3f}")
    print("\nTop 40 head inputs by |phi| (* = in the path ground truth):")
    for k, i in enumerate(input_order[:40]):
        print(f"  {k + 1:3d} {labels[i]:9s} {'*' if labels[i] in path_gt else ' '} phi = {phi[i]: .3f} "
              f"[{lo[i]: .3f}, {hi[i]: .3f}]  se_mc = {r['se_mc'][i]:.3f}")
    print(f"\nGround-truth heads: phi and rank (of 432) of each input; brackets = not in the path ground truth")
    for cls, hs in res["gt_heads"].items():
        for h, d in hs.items():
            cells = [(f"{c} {d[c]['phi']: .3f} #{d[c]['rank']:<3d}" if d[c]["in_path_gt"]
                      else f"[{c} {d[c]['phi']: .3f} #{d[c]['rank']:<3d}]") for c in "qkv"]
            print(f"  {cls:18s} {h:6s} head #{d['head_rank']:<3d}  " + "  ".join(cells))
    print("\nMLPs: " + ", ".join(f"{labels[i]} {phi[i]:.3f}" for i in range(len(labels)) if labels[i].startswith("MLP")))
    print(f"\npath AUROC (|phi|, 74 positives of 432) = {res['path_auroc']:.3f}; "
          f"top-74 overlap = {res['top_74_path_overlap']}/74")
    print(f"head AUROC (|phi_q|+|phi_k|+|phi_v|, 26 of 144) = {res['head_auroc']:.3f}; "
          f"top-26 overlap = {res['top_26_head_overlap']}/26")
    if head_game:
        print(f"correlation of whole-head phi ({head_game['file']}) with phi_q+phi_k+phi_v: "
              f"{head_game['corr_phi_head_vs_sum_qkv']:.3f}")
    print("wrote", stem + ".json")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"total {time.time() - t0:.0f} s")
