#!/usr/bin/env python
"""Run exact node-level CF Shapley (methods/cf_shapley) on one TracrBench case and score it against the
compiler-derived ground truth.

Writes <out-dir>/<case>.json, <case>_v_mean.npy and <case>_phi_pairs.npy (same format as benchmarks/interpbench).
Usage: run_cf_shapley.py --case make_sorting [--pairing index|all] [--n-samples 1000] [--threads 4] [--out-dir DIR]
       run_cf_shapley.py --case all          # every one of the 57 cases, skipping those already done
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
from benchmarks.tracrbench import tracrbench as tb  # noqa: E402
from evaluation.metrics import confusion, node_auroc  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402

SHARE_THRESHOLD = 0.03  # a component is predicted in-circuit iff |phi| >= SHARE_THRESHOLD * v(all) (as InterpBench)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def auroc_or_none(scores, positives):
    """Node AUROC, or None when there is no positive or no negative player (AUROC undefined)."""
    if positives.all() or not positives.any():
        return None
    return node_auroc(scores, positives)


def run_case(name, a, inputs=None):
    """inputs: optional prebuilt (case, clean, corrupt), e.g. for programs outside TracrBench."""
    out_json = os.path.join(a.out_dir, f"{name}.json")
    if os.path.exists(out_json) and not a.overwrite:
        print("exists, skipping:", out_json)
        return
    case, clean, corrupt = inputs if inputs is not None else tb.get_inputs(name, a.n_samples, a.pairing, a.seed)
    gt = case.gt
    categorical = case.is_categorical()

    # Classification cases use KL explicitly (an unsigned distance, not Eq. 5's subtraction): kept from earlier runs.
    r = cf_shapley.compute(case.model, clean, corrupt, categorical, a.batch_size, a.n_bootstrap, a.seed,
                           nte_fn=cf_shapley.kl_divergence if categorical else None)
    labels, phi, v_all, v_mean = r["players"], r["phi"], r["v_all"], r["v_mean"]
    lo, hi = r["phi_ci95"]
    n = len(labels)
    np.save(os.path.join(a.out_dir, f"{name}_v_mean.npy"), v_mean)
    np.save(os.path.join(a.out_dir, f"{name}_phi_pairs.npy"), r["phi_pairs"])

    # GT components whose output never changes on these inputs: invisible to any resample-ablation method.
    constant = tb.constant_components(case.model, t.cat([clean, corrupt]), sorted(gt))
    observable = gt - set(constant)
    scores = np.abs(phi)
    positives = np.array([lab in gt for lab in labels])
    positives_obs = np.array([lab in observable for lab in labels])
    order = np.argsort(-scores)
    top_k = {labels[i] for i in order[:len(gt)]}
    share = phi / v_all if v_all else np.zeros(n)
    pred = {labels[i] for i in range(n) if abs(share[i]) >= SHARE_THRESHOLD}
    res = {
        "case": name, "task": "classification" if categorical else "regression", "mode": "exact",
        "pairing": a.pairing, "n_pairs": r["n_pairs"], "players": labels, "gt_components": sorted(gt),
        "gt_constant_components": constant, "gt_ops": {k: [list(o) for o in v] for k, v in case.gt_ops.items()},
        "gt_edges": sorted(case.gt_edges), "no_op_components": case.ground_truth.no_ops,
        "phi": phi.tolist(), "phi_ci95": [lo.tolist(), hi.tolist()], "share": share.tolist(),
        "v_all": v_all, "singleton_values": {labels[i]: float(v_mean[1 << i]) for i in range(n)},
        "share_threshold": SHARE_THRESHOLD, "predicted_nodes": sorted(pred),
        "confusion": confusion(pred, gt, labels), "confusion_observable_gt": confusion(pred, observable, labels),
        "node_auroc": auroc_or_none(scores, positives), "node_auroc_observable_gt": auroc_or_none(scores, positives_obs),
        "top_k_equals_gt": top_k == gt, "top_k": sorted(top_k), "runtime_s": r["runtime_s"],
    }
    write_json(out_json, res)
    print(f"\n{name} ({res['task']}, exact), {r['n_pairs']} pairs, v(all) = {v_all:.4g}")
    for i in order:
        tag = "GT" if positives[i] else "  "
        tag += "c" if labels[i] in constant else " "
        print(f"  {tag} {labels[i]:6s} phi = {phi[i]: .4g} [{lo[i]: .4g}, {hi[i]: .4g}] share = {share[i]: .4f}")
    print(f"pred (|share|>={SHARE_THRESHOLD}) = {sorted(pred)}; GT = {sorted(gt)} (constant on inputs: {constant})")
    print(f"node AUROC = {res['node_auroc']}, vs observable GT = {res['node_auroc_observable_gt']}")
    print("wrote", out_json)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, help="a TracrBench program name, e.g. make_sorting, or 'all'")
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
    for name in (tb.CASES if a.case == "all" else [a.case]):
        run_case(name, a)


if __name__ == "__main__":
    main()
