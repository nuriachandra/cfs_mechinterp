#!/usr/bin/env python
"""Score ACDC and CF Shapley at node level against HF edges.pkl and write results.csv (+ helper tables).

Players / nodes = attention heads and MLPs only (embeddings, resid nodes, output excluded).
GT nodes = components touched by any edge in HF edges.pkl (interpbench.component_of).
ACDC node set = components touching >= 1 kept edge in final_circuit.pkl (raw circuit; also checked against the
prepared circuit). ACDC node AUROC = pessimistic AUC over the 16-threshold grid, using the authors' functions
(copied verbatim into evaluation/metrics.py).
CF Shapley: predicted iff |phi_c| >= 0.03 * v(all); AUROC from |phi|; top-k with k = |GT|.
Only reads result files.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import absl.logging  # noqa: E402

absl.logging.set_verbosity("error")
from common import CASES, HERE, PILOT, PILOT_DIR, ROOT, cf_shapley, cf_shapley_json_path, ib, load_hf  # noqa: E402
from evaluation.metrics import confusion, node_auroc, pessimistic_auc, roc_points  # noqa: E402
from circuits_benchmark.utils.circuit.circuit import Circuit  # noqa: E402
from circuits_benchmark.utils.circuit.prepare_circuit import prepare_circuit_for_evaluation  # noqa: E402

THRESHOLDS = ib.ACDC_THRESHOLDS
PRIMARY = 0.01
SHARE = 0.03


def acdc_dir(case, th):
    if case in PILOT:
        return os.path.join(PILOT_DIR, "acdc", "results", f"case_{case}", f"t_{th}")
    return os.path.join(HERE, "results", "acdc", f"case_{case}", f"t_{th}")


def acdc_nodes(case, th):
    d = acdc_dir(case, th)
    fc = os.path.join(d, "final_circuit.pkl")
    rp = os.path.join(d, "acdc", case, "interp_bench", f"threshold_{th}", "result.pkl")
    if not (os.path.exists(fc) and os.path.exists(rp)):
        return None, None
    raw = Circuit.load(fc)
    nodes = ib.circuit_components(raw)
    prep = ib.circuit_components(prepare_circuit_for_evaluation(raw, True))
    st = os.path.join(d, "status.json")
    rt = json.load(open(st)).get("runtime_s") if os.path.exists(st) else None
    return nodes, {"prepared_equal": prep == nodes, "raw_edges": raw.number_of_edges(), "runtime_s": rt,
                   "prepared_nodes": sorted(prep)}


def cf_shapley_json(case):
    p = cf_shapley_json_path(case)
    return (json.load(open(p)), p) if os.path.exists(p) else (None, p)


def main():
    pre = {r["case"]: r for r in json.load(open(os.path.join(HERE, "results", "precheck.json")))}
    rows, sweep_rows = [], []
    skipped = set(pd.read_csv(os.path.join(HERE, "results", "cost_estimate.csv"), dtype={"case": str})
                  .query("skip").case)  # exact CF Shapley > 30 min: both methods skipped (user's scope change)
    print("skipped cases:", sorted(skipped))
    for case in [c for c in CASES if c not in skipped]:
        model, edges = load_hf(case)
        players = [lab for lab, _, _ in cf_shapley.get_players(model)]
        gt = ib.gt_components(edges)
        k = len(gt)
        base = dict(case=case, pilot=case in PILOT, task=pre[case]["task"], is_trivial=pre[case]["is_trivial"],
                    n_players=len(players), n_gt=k, gt_nodes=" ".join(sorted(gt)),
                    precheck_inputs_valid=pre[case]["inputs_valid"])

        # ---------- ACDC ----------
        pts, n_ok = [], 0
        for th in THRESHOLDS:
            nodes, info = acdc_nodes(case, th)
            if nodes is None:
                sweep_rows.append(dict(case=case, threshold=th, status="missing"))
                continue
            n_ok += 1
            cm = confusion(nodes, gt, players)
            sweep_rows.append(dict(case=case, threshold=th, status="ok", nodes=" ".join(sorted(nodes)), **cm, **info))
            pts.append((cm["FPR"], cm["recall"]))
        prim = next((r for r in sweep_rows if r["case"] == case and r["threshold"] == PRIMARY and r["status"] == "ok"), None)
        r = dict(base, method="ACDC", threshold="t=0.01",
                 metric="mse" if pre[case]["task"] == "regression" else "kl_div")
        if prim:
            r.update({c: prim[c] for c in ("TP", "FP", "FN", "TN", "precision", "recall", "FPR", "accuracy")})
            r["predicted_nodes"] = prim["nodes"]
        if len(pts) == len(THRESHOLDS):
            xs, ys, _, _ = roc_points([p[0] for p in pts], [p[1] for p in pts])
            r["node_auroc"] = pessimistic_auc(xs, ys)
        r["n_thresholds_ok"] = n_ok
        # top-k for ACDC: does any grid threshold give exactly the GT node set?
        r["top_k_equals_gt"] = None
        r["exact_gt_thresholds"] = " ".join(str(s["threshold"]) for s in sweep_rows
                                            if s["case"] == case and s.get("status") == "ok"
                                            and set(s["nodes"].split()) == gt) or "none"
        r["source"] = os.path.relpath(acdc_dir(case, PRIMARY), ROOT)
        rows.append(r)

        # ---------- CF Shapley ----------
        js, path = cf_shapley_json(case)
        r = dict(base, method="CF Shapley", threshold=f"|phi|>={SHARE}*v(all)")
        if js:
            assert js["players"] == players and set(js["gt_components"]) == gt
            phi = np.array(js["phi"]); v_all = js["v_all"]
            pred = {players[i] for i in range(len(players)) if abs(phi[i]) >= SHARE * v_all}
            r.update(confusion(pred, gt, players))
            scores = np.abs(phi)
            order = np.argsort(-scores)
            r.update(predicted_nodes=" ".join(sorted(pred)), node_auroc=node_auroc(scores, np.array([p in gt for p in players])),
                     top_k_equals_gt={players[i] for i in order[:k]} == gt,
                     metric="mse" if js["task"] == "regression" else "kl",
                     v_all=v_all, mode=js.get("mode", "exact"), pairing=js["pairing"], n_pairs=js["n_pairs"],
                     min_gt_share=min(abs(phi[i]) / v_all for i in range(len(players)) if players[i] in gt),
                     max_nongt_share=max((abs(phi[i]) / v_all for i in range(len(players)) if players[i] not in gt), default=0),
                     shares=" ".join(f"{players[i]}:{phi[i] / v_all:.4f}" for i in order),
                     source=os.path.relpath(path, ROOT))
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results.csv"), index=False)
    pd.DataFrame(sweep_rows).to_csv(os.path.join(HERE, "results", "acdc_sweep_nodes.csv"), index=False)
    cols = ["case", "pilot", "method", "n_gt", "TP", "FP", "FN", "TN", "precision", "recall", "FPR", "accuracy",
            "node_auroc", "top_k_equals_gt"]
    pd.set_option("display.width", 250)
    print(df[cols].to_string())
    for sub, name in ((df, f"all {df.case.nunique()} evaluated"), (df[~df.pilot], "non-pilot")):
        print(f"\nmeans over {name}:")
        print(sub.groupby("method")[["accuracy", "precision", "recall", "FPR", "node_auroc"]].mean())


if __name__ == "__main__":
    main()
