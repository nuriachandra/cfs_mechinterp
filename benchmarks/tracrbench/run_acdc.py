#!/usr/bin/env python
"""Run ACDC on one TracrBench case over a threshold grid and score each circuit against the ground truth.

ACDC is the InterpBench authors' AutoCircuit-based implementation, unmodified (methods/acdc/README.md): we call
circuits_benchmark's ACDCRunner.run() directly with our compiled model and inputs (the upstream CLI only knows
InterpBench cases). Metric: kl_div for categorical outputs, mse for numerical ones, as upstream chooses it.

Writes <out-dir>/<case>.json (per threshold: predicted nodes, confusion vs GT and vs observable GT; pessimistic
node AUC over the grid) and <out-dir>/<case>/threshold_<th>/final_circuit.pkl.
Usage: run_acdc.py --case make_sorting [--thresholds 0.01 0.1 ...] [--n-samples 1000] [--seed 1234]
       run_acdc.py --case all
"""
import argparse
import json
import os
import sys
import time

import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
import absl.logging  # noqa: E402

absl.logging.set_verbosity("error")
from circuits_benchmark.commands.algorithms.acdc import ACDCRunner  # noqa: E402
from circuits_benchmark.commands.algorithms.legacy_acdc import ACDCConfig  # noqa: E402

from benchmarks.tracrbench import tracrbench as tb  # noqa: E402
from evaluation.components import all_components, circuit_components  # noqa: E402
from evaluation.metrics import confusion, pessimistic_auc  # noqa: E402


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def acdc_nodes(case, clean, corrupt, threshold, seed, out_dir, threads):
    """Node set of the ACDC circuit at one threshold (upstream ACDCRunner.run, unmodified)."""
    os.makedirs(out_dir, exist_ok=True)
    config = ACDCConfig(threshold=threshold, seed=seed, data_size=len(clean), torch_num_threads=threads,
                        output_dir=out_dir, device="cpu", using_wandb=False)
    runner = ACDCRunner(case, config=config)   # case provides get_name() / get_max_seq_len()
    with t.no_grad():
        clean_out = case.model(clean).argmax(-1).unsqueeze(-1)
        corrupt_out = case.model(corrupt).argmax(-1).unsqueeze(-1)
    metric = "kl_div" if case.is_categorical() else "mse"
    circuit = runner.run(case.model, clean, clean_out, corrupt, corrupt_out, metric)
    return circuit_components(circuit)


def run_case(name, a, inputs=None):
    """inputs: optional prebuilt (case, clean, corrupt), e.g. for programs outside TracrBench."""
    out_json = os.path.join(a.out_dir, f"{name}.json")
    if os.path.exists(out_json) and not a.overwrite:
        print("exists, skipping:", out_json)
        return
    case, clean, corrupt = inputs if inputs is not None else tb.get_inputs(name, a.n_samples, "index", a.seed)
    gt = case.gt
    players = all_components(case.model.cfg.n_layers, case.model.cfg.n_heads)
    constant = tb.constant_components(case.model, t.cat([clean, corrupt]), sorted(gt))
    observable = gt - set(constant)
    rows = []
    for th in a.thresholds:
        start = time.time()
        nodes = acdc_nodes(case, clean, corrupt, th, a.seed, os.path.join(a.out_dir, name, f"threshold_{th}"),
                           a.threads)
        rows.append({"threshold": th, "predicted_nodes": sorted(nodes), "confusion": confusion(nodes, gt, players),
                     "confusion_observable_gt": confusion(nodes, observable, players),
                     "runtime_s": round(time.time() - start, 2)})
        c = rows[-1]["confusion"]
        print(f"{name} t={th}: nodes={sorted(nodes)} TPR={c['recall']:.2f} FPR={c['FPR']:.2f}", flush=True)

    def auc(key):
        tpr = [r[key]["recall"] for r in rows]
        fpr = [r[key]["FPR"] for r in rows]
        if any(x != x for x in tpr + fpr):   # nan: no positives or no negatives
            return None
        return pessimistic_auc(fpr, tpr)

    write_json(out_json, {
        "case": name, "task": "classification" if case.is_categorical() else "regression",
        "metric": "kl_div" if case.is_categorical() else "mse", "n_pairs": len(clean), "seed": a.seed,
        "players": players, "gt_components": sorted(gt), "gt_constant_components": constant,
        "gt_edges": sorted(case.gt_edges), "no_op_components": case.ground_truth.no_ops, "thresholds": rows,
        "pessimistic_node_auc": auc("confusion"), "pessimistic_node_auc_observable_gt": auc("confusion_observable_gt"),
    })
    print("wrote", out_json)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, help="a TracrBench program name, e.g. make_sorting, or 'all'")
    p.add_argument("--thresholds", type=float, nargs="*", default=tb.ACDC_THRESHOLDS)
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-dir", default=os.path.join(HERE, "results", "acdc"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    t.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    for name in (tb.CASES if a.case == "all" else [a.case]):
        run_case(name, a)


if __name__ == "__main__":
    main()
