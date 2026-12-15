#!/usr/bin/env python
"""Estimate the exact-enumeration CF Shapley runtime per case; skip cases estimated over 30 minutes (user's cutoff).

Cost model: (2^n coalitions) x (pairs) sequence-forwards x (measured seconds per sequence-forward).
The reference cost is measured on completed 2-layer case 13 (exact run in this directory: 1,000 pairs,
1,024 coalitions, seq len 10). Its wall time includes a run concurrent with the ACDC sweep, so it is a
realistic rather than best-case cost. 4-layer models cost more per forward, so for case 21 this is a lower bound.
Writes results/cost_estimate.csv.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CASES, HERE, cf_shapley_json_path  # noqa: E402

CUTOFF_S = 30 * 60
ref = json.load(open(cf_shapley_json_path("13")))
per_seq = ref["runtime_s"] / (2 ** len(ref["players"]) * ref["n_pairs"])
pre = {r["case"]: r for r in json.load(open(os.path.join(HERE, "results", "precheck.json")))}

rows = []
for c in CASES:
    n = pre[c]["n_players"]
    pairs = 256 * 256 if c == "3" else 1000  # case 3: --pairing all over its 256 unique inputs
    fwd = 2 ** n * pairs
    est = fwd * per_seq
    p = cf_shapley_json_path(c)
    actual = json.load(open(p))["runtime_s"] if os.path.exists(p) else None
    rows.append(dict(case=c, n_layers=pre[c]["n_layers"], n_players=n, n_coalitions=2 ** n, pairs=pairs,
                     seq_forwards=fwd, est_runtime_s=round(est, 1), est_runtime_h=round(est / 3600, 2),
                     actual_runtime_s=actual,
                     # a measured completed exact run overrides the estimate (case 3: 303 s actual)
                     skip=(actual is None or actual > CUTOFF_S) and est > CUTOFF_S))
# Most optimistic per-sequence cost seen: case 3 pilot (big 8192-row batches, seq len 5, ran alone).
c3 = json.load(open(cf_shapley_json_path("3")))
per_seq_c3 = c3["runtime_s"] / (2 ** 10 * c3["n_pairs"])
# Directly measured 4-layer cost on case 21 (one coalition forward on its 1,000 pairs, 2 threads, ACDC running):
# 0.1095 s per coalition, see logs/case21_timing.log.
for r in rows:
    r["est_runtime_h_optimistic"] = round(r["seq_forwards"] * per_seq_c3 / 3600, 2)
    r["est_runtime_h_case21_measured_fwd"] = round(r["n_coalitions"] * 0.1095 / 3600, 2) if r["case"] == "21" else None
df = pd.DataFrame(rows)
print(f"optimistic: case 3, {per_seq_c3 * 1e6:.2f} us per sequence-forward")
df.to_csv(os.path.join(HERE, "results", "cost_estimate.csv"), index=False)
print(f"reference: case 13, {ref['runtime_s']} s / (1024 x 1000) = {per_seq * 1e6:.2f} us per sequence-forward")
print(df.to_string())
