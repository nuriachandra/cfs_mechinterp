#!/usr/bin/env python
"""Build results.csv, AUROCs and ROC plots from the raw sweep outputs.

Run with the interpbench env. Only reads files; never re-runs ACDC.
Success of a point is judged by result.pkl existing, not by any exit code.

ROC treatment (primary, identical for both cases):
  make_monotonically_increasing + pessimistic_auc (evaluation/metrics.py), copied verbatim from the authors' branch
  (origin/cybershiptrooper/new_experiments:interp_utils/circuit_discovery/pessimistic_roc.py),
  with endpoints (0,0) and (1,1) appended exactly as notebooks/circuit_discovery_comparison.ipynb does.
Secondary: trapezoid on the same monotone points with the same endpoints.
"""
import json, os, pickle, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, *[os.pardir] * 5))
sys.path.insert(0, ROOT)

from circuits_benchmark.utils.circuit.circuit import Circuit
from circuits_benchmark.utils.circuit.prepare_circuit import prepare_circuit_for_evaluation
from benchmarks.interpbench.interpbench import ACDC_THRESHOLDS as THRESHOLDS  # noqa: E402
from evaluation.metrics import pessimistic_auc, roc_points  # noqa: E402

CASES = {"3": "regression", "13": "classification"}


def main():
    rows = []
    for case, kind in CASES.items():
        for th in THRESHOLDS:
            d = os.path.join(HERE, "results", f"case_{case}", f"t_{th}")
            rp = os.path.join(d, "acdc", case, "interp_bench", f"threshold_{th}", "result.pkl")
            row = {"case": case, "task_type": kind, "threshold": th}
            st = json.load(open(os.path.join(d, "status.json"))) if os.path.exists(os.path.join(d, "status.json")) else {}
            row["runtime_s"] = round(st.get("runtime_s", float("nan")), 2)
            if not os.path.exists(rp):
                row["status"] = "failed"
                rows.append(row)
                continue
            r = pickle.load(open(rp, "rb"))
            raw = Circuit.load(os.path.join(d, "final_circuit.pkl"))
            prepared = prepare_circuit_for_evaluation(raw, True)
            pos = set(r.edges.true_positive) | set(r.edges.false_positive)
            # cross-check: the prepared raw circuit must equal TP+FP stored by the repo's evaluation
            assert set(prepared.edges) == pos, f"edge mismatch at case {case} t={th}"
            row.update(
                node_tpr=r.nodes.tpr, node_fpr=r.nodes.fpr, edge_tpr=r.edges.tpr, edge_fpr=r.edges.fpr,
                raw_acdc_edges=raw.number_of_edges(),
                eval_edges=len(pos), eval_nodes=len(set(r.nodes.true_positive) | set(r.nodes.false_positive)),
                gt_edges=len(set(r.edges.true_positive) | set(r.edges.false_negative)),
                gt_nodes=len(set(r.nodes.true_positive) | set(r.nodes.false_negative)),
                full_edges=len(pos | set(r.edges.false_negative) | set(r.edges.true_negative)),
                full_nodes=len(set(r.nodes.true_positive) | set(r.nodes.false_positive)
                               | set(r.nodes.false_negative) | set(r.nodes.true_negative)),
                status="ok",
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results.csv"), index=False)

    aucs = []
    for case, kind in CASES.items():
        g = df[(df.case == case) & (df.status == "ok")].sort_values("threshold", ascending=False)
        rec = {"case": case, "task_type": kind, "n_thresholds_ok": len(g), "n_thresholds_total": len(THRESHOLDS)}
        for level in ("edge", "node"):
            xs, ys, rx, ry = roc_points(g[f"{level}_fpr"].tolist(), g[f"{level}_tpr"].tolist())
            rec[f"{level}_auroc_pessimistic"] = pessimistic_auc(xs, ys)
            rec[f"{level}_auroc_trapezoid"] = float(np.trapz(ys, xs))
            rec[f"{level}_points_removed_nonmonotone"] = len(rx)
        aucs.append(rec)
    auc_df = pd.DataFrame(aucs)
    auc_df.to_csv(os.path.join(HERE, "auroc.csv"), index=False)
    print(auc_df.to_string())

    plot(df, auc_df)


def plot(df, auc_df):
    edge_c, node_c, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, (case, kind) in zip(axes, CASES.items()):
        g = df[(df.case == case) & (df.status == "ok")].sort_values("threshold", ascending=False)
        rec = auc_df[auc_df.case == case].iloc[0]
        for level, color, marker, label in (("edge", edge_c, "o", "Edge"), ("node", node_c, "s", "Node")):
            xs, ys, _, _ = roc_points(g[f"{level}_fpr"].tolist(), g[f"{level}_tpr"].tolist())
            ax.step(xs, ys, where="post", color=color, lw=2,
                    label=f"{label} (AUROC {rec[f'{level}_auroc_pessimistic']:.3f})")
            ax.plot(xs[1:-1], ys[1:-1], marker, color=color, ms=6, mec="white", mew=1, ls="none")
        ax.plot([0, 1], [0, 1], color=muted, lw=1, ls="--", label="Random")
        ax.set_title(f"Case {case} ({kind})", color=ink, fontsize=12)
        ax.set_xlabel("False positive rate", color=muted)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.grid(color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set_ylabel("True positive rate", color=muted)
    fig.suptitle("ACDC on InterpBench SIIT models: pessimistic ROC", color=ink, fontsize=13)
    fig.tight_layout()
    out = os.path.join(HERE, "roc_cases_3_13.png")
    fig.savefig(out, dpi=170, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
