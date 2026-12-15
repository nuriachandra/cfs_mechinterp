#!/usr/bin/env python
"""POST-HOC diagnostics (thresholds chosen on the evaluation data itself; not the primary result).
1. CF Shapley: mean node accuracy vs share threshold; the feasible range for a perfect single threshold.
2. ACDC: mean node accuracy per grid threshold; 0.01 relative to the case's total effect v(all).
3. Overdetermination: v(GT only), v(non-GT only), singleton values, relative to v(all).
Writes results/posthoc_*.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, cf_shapley_json_path  # noqa: E402

res = pd.read_csv(os.path.join(HERE, "results.csv"), dtype={"case": str})
cases = list(res.case.unique())


def shap(c):
    p = cf_shapley_json_path(c)
    vp = p.replace(".json", "_v_mean.npy")
    return json.load(open(p)), np.load(vp)


# 1. CF Shapley share-threshold sweep
grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2]
rows = []
for c in cases:
    d, v = shap(c)
    P, gt, va = d["players"], set(d["gt_components"]), d["v_all"]
    sh = np.abs(np.array(d["phi"])) / va
    for th in grid:
        pred = {P[i] for i in range(len(P)) if sh[i] >= th}
        rows.append(dict(case=c, share_threshold=th, accuracy=np.mean([(p in pred) == (p in gt) for p in P]),
                         exact=pred == gt))
s = pd.DataFrame(rows)
s.to_csv(os.path.join(HERE, "results", "posthoc_cf_shapley_share_sweep.csv"), index=False)
print("CF Shapley: mean accuracy / #cases exactly right, per share threshold (post hoc)")
print(s.groupby("share_threshold").agg(mean_acc=("accuracy", "mean"), n_exact=("exact", "sum")).to_string())
sr = res[res.method == "CF Shapley"]
print(f"feasible single threshold needs > max non-GT share {sr.max_nongt_share.max():.4f} "
      f"(case {sr.loc[sr.max_nongt_share.idxmax(), 'case']}) and <= min GT share {sr.min_gt_share.min():.4f} "
      f"(case {sr.loc[sr.min_gt_share.idxmin(), 'case']})")

# 2. ACDC grid
sw = pd.read_csv(os.path.join(HERE, "results", "acdc_sweep_nodes.csv"), dtype={"case": str})
sw = sw[sw.case.isin(cases) & (sw.status == "ok")]
sw["exact"] = sw.FP.eq(0) & sw.FN.eq(0)
print("\nACDC: mean accuracy / #cases exactly right, per grid threshold (post hoc)")
print(sw.groupby("threshold").agg(mean_acc=("accuracy", "mean"), n_exact=("exact", "sum"), n=("case", "size")).to_string())
sw.groupby("threshold").agg(mean_acc=("accuracy", "mean"), n_exact=("exact", "sum")).to_csv(
    os.path.join(HERE, "results", "posthoc_acdc_threshold_means.csv"))

# 3. overdetermination + scale
rows = []
for c in cases:
    d, v = shap(c)
    P, gt, va = d["players"], set(d["gt_components"]), d["v_all"]
    gm = sum(1 << i for i, p in enumerate(P) if p in gt)
    nm = sum(1 << i for i, p in enumerate(P) if p not in gt)
    a = res[(res.case == c) & (res.method == "ACDC")].iloc[0]
    rows.append(dict(case=c, task=d["task"], v_all=va, acdc_t_over_v_all=0.01 / va,
                     v_gt_over_v_all=v[gm] / va, v_nongt_over_v_all=v[nm] / va,
                     max_nongt_singleton_over_v_all=max(v[1 << i] / va for i, p in enumerate(P) if p not in gt),
                     acdc_FP=a.FP, cf_shapley_FP=res[(res.case == c) & (res.method == "CF Shapley")].iloc[0].FP))
o = pd.DataFrame(rows)
o.to_csv(os.path.join(HERE, "results", "posthoc_overdetermination.csv"), index=False)
pd.set_option("display.width", 250)
print("\n" + o.to_string(float_format=lambda x: f"{x:.4g}"))
