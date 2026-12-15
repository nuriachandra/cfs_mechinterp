#!/usr/bin/env python
"""Run exact node-level CF Shapley (methods/cf_shapley) on one InterpBench case and score it against edges.pkl.

Writes <out-dir>/case{N}.json, case{N}_v_mean.npy and case{N}_phi_pairs.npy.
Usage: run_cf_shapley.py --case 4 [--pairing index|all] [--n-samples 1000] [--threads 4] [--out-dir DIR]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import absl.logging  # noqa: E402

absl.logging.set_verbosity("error")
from benchmarks.interpbench import interpbench as ib  # noqa: E402
from evaluation.metrics import node_auroc  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402

SHARE_THRESHOLD = 0.03  # a component is predicted in-circuit iff |phi| >= SHARE_THRESHOLD * v(all)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--pairing", choices=["index", "all"], default="index",
                   help="index: pair the i-th clean with the i-th corrupted input; all: every combination")
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-dir", default=os.path.join(HERE, "results", "cf_shapley"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    t.set_grad_enabled(False)
    t.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    stem = f"case{a.case}"
    out_json = os.path.join(a.out_dir, f"{stem}.json")
    if os.path.exists(out_json) and not a.overwrite:
        print("exists, skipping:", out_json)
        return

    model, edges = ib.load_hf_case(a.case)
    gt = ib.gt_components(edges)
    categorical = model.cfg.d_vocab_out > 1
    case, clean, corrupt = ib.get_inputs(a.case, a.n_samples, a.pairing)
    assert case.is_categorical() == categorical

    # Classification cases use KL explicitly (an unsigned distance, not Eq. 5's subtraction): kept from earlier runs.
    r = cf_shapley.compute(model, clean, corrupt, categorical, a.batch_size, a.n_bootstrap, a.seed,
                           nte_fn=cf_shapley.kl_divergence if categorical else None)
    labels, phi, v_all, v_mean = r["players"], r["phi"], r["v_all"], r["v_mean"]
    lo, hi = r["phi_ci95"]
    n = len(labels)
    np.save(os.path.join(a.out_dir, f"{stem}_v_mean.npy"), v_mean)
    np.save(os.path.join(a.out_dir, f"{stem}_phi_pairs.npy"), r["phi_pairs"])

    scores = np.abs(phi)
    positives = np.array([lab in gt for lab in labels])
    order = np.argsort(-scores)
    top_k = {labels[i] for i in order[:len(gt)]}
    share = phi / v_all
    pred = {labels[i] for i in range(n) if abs(share[i]) >= SHARE_THRESHOLD}
    res = {
        "case": a.case, "task": "classification" if categorical else "regression", "mode": "exact",
        "pairing": a.pairing, "n_pairs": r["n_pairs"], "players": labels, "gt_components": sorted(gt),
        "phi": phi.tolist(), "phi_ci95": [lo.tolist(), hi.tolist()], "share": share.tolist(),
        "v_all": v_all, "singleton_values": {labels[i]: float(v_mean[1 << i]) for i in range(n)},
        "share_threshold": SHARE_THRESHOLD, "predicted_nodes": sorted(pred),
        "node_auroc": node_auroc(scores, positives), "top_k_equals_gt": top_k == gt, "top_k": sorted(top_k),
        "runtime_s": r["runtime_s"],
    }
    write_json(out_json, res)
    print(f"\ncase {a.case} ({res['task']}, exact), {r['n_pairs']} pairs, v(all) = {v_all:.4g}")
    for i in order:
        print(f"  {'GT' if positives[i] else '  '} {labels[i]:6s} phi = {phi[i]: .4g} [{lo[i]: .4g}, {hi[i]: .4g}]"
              f" share = {share[i]: .4f}")
    print(f"pred (|share|>={SHARE_THRESHOLD}) = {sorted(pred)}; GT = {sorted(gt)}")
    print(f"node AUROC = {res['node_auroc']:.3f}, top-{len(gt)} = GT: {res['top_k_equals_gt']}")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
