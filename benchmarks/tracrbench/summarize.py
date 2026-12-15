#!/usr/bin/env python
"""Summarise results/cf_shapley/*.json and results/acdc/*.json into results/summary.csv and print totals.

Usage: summarize.py [--results DIR] [--acdc-threshold 0.01]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from benchmarks.tracrbench.tracrbench import CASES  # noqa: E402


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(HERE, "results"))
    p.add_argument("--acdc-threshold", type=float, default=0.01)
    a = p.parse_args()
    rows = []
    for name in CASES:
        cfs = load(os.path.join(a.results, "cf_shapley", f"{name}.json"))
        acdc = load(os.path.join(a.results, "acdc", f"{name}.json"))
        row = {"case": name}
        src = cfs or acdc
        if src:
            gt = set(src["gt_components"])
            observable = gt - set(src["gt_constant_components"])
            row.update(n_gt=len(gt), n_constant_gt=len(gt - observable), n_no_ops=len(src["no_op_components"]))
        if cfs:
            pred = set(cfs["predicted_nodes"])
            row.update(cfs_pred_eq_gt=pred == gt, cfs_pred_eq_observable_gt=pred == observable,
                       cfs_auroc=cfs["node_auroc"], cfs_auroc_observable=cfs["node_auroc_observable_gt"])
        if acdc:
            at = next((r for r in acdc["thresholds"] if r["threshold"] == a.acdc_threshold), None)
            if at:
                pred = set(at["predicted_nodes"])
                row.update(acdc_pred_eq_gt=pred == gt, acdc_pred_eq_observable_gt=pred == observable)
            row.update(acdc_pessimistic_auc=acdc["pessimistic_node_auc"],
                       acdc_pessimistic_auc_observable=acdc["pessimistic_node_auc_observable_gt"])
        rows.append(row)

    out = os.path.join(a.results, "summary.csv")
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "case", k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def count(key):
        vals = [r[key] for r in rows if key in r]
        return f"{sum(vals)}/{len(vals)}"

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return f"{np.mean(vals):.3f} over {len(vals)} cases" if vals else "-"

    print(f"CF Shapley (|share| >= 0.03): predicted == GT {count('cfs_pred_eq_gt')}, "
          f"== observable GT {count('cfs_pred_eq_observable_gt')}; node AUROC {mean('cfs_auroc')}, "
          f"vs observable GT {mean('cfs_auroc_observable')}")
    print(f"ACDC (t = {a.acdc_threshold}): predicted == GT {count('acdc_pred_eq_gt')}, "
          f"== observable GT {count('acdc_pred_eq_observable_gt')}; pessimistic node AUC {mean('acdc_pessimistic_auc')},"
          f" vs observable GT {mean('acdc_pessimistic_auc_observable')}")
    print("wrote", out)
    for r in rows:
        bad = [k for k in ("cfs_pred_eq_observable_gt", "acdc_pred_eq_observable_gt") if r.get(k) is False]
        if bad:
            print("  differs from observable GT:", r["case"], bad)


if __name__ == "__main__":
    main()
