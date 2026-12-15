#!/usr/bin/env python
"""Compare ACDC and CF Shapley on IOI in GPT-2 small, against Wang et al.'s circuit and by faithfulness.

Each method is scored from its own output, converted by one fixed rule:
  ACDC        a circuit per threshold. Heads: touched by a kept edge. Head inputs: with a kept incoming edge.
  CF Shapley  a ranking by |phi|. Heads: the whole-head run. Head inputs: the q/k/v run.

1. Reproduction check: our ACDC runs' node TPR / FPR against ACDC's released points, threshold by threshold.
2. ROC and pessimistic AUC (ACDC's procedure) at two levels: heads (26 of 144) and head inputs (74 of 432).
   CF Shapley AUCs get a 95% bootstrap interval over prompt pairs.
3. Faithfulness on the 100 test prompts (not used by either method): keep the circuit, resample-ablate everything
   else; logit difference recovered and KL to the full model, against circuit size.
4. Cost: forward passes and wall time.

Writes <out-dir>/compare.json, roc.png, faithfulness.png, summary.md.
Usage: compare.py [--m 10] [--acdc-dir results/acdc_h100] [--device cuda]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
from benchmarks.ioi_gpt2_small import ioi_gpt2_small as ioi  # noqa: E402
from benchmarks.ioi_gpt2_small.faithfulness import CircuitEvaluator  # noqa: E402
from evaluation.components import all_components  # noqa: E402
from evaluation.metrics import ranking_roc_points, roc_auc_acdc_style  # noqa: E402

RES = os.path.join(HERE, "results")
METRICS = ("logit_diff", "kl_div")
HEADS = [c for c in all_components(12, 12) if not c.startswith("MLP")]
INPUTS = [f"{h}.{c}" for h in HEADS for c in "qkv"]


def rate(pred, gt, universe):
    pred = set(pred) & set(universe)
    return len(pred - gt) / (len(universe) - len(gt)), len(pred & gt) / len(gt)


def load_acdc(metric, acdc_dir):
    """ACDC runs, largest threshold first; head inputs recomputed from the saved edges with the current rule."""
    from benchmarks.ioi_gpt2_small.run_acdc import acdc_head_inputs
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(acdc_dir, metric, "threshold_*.json"))]
    for r in runs:
        r["head_inputs"] = acdc_head_inputs(r["edges"])
    return sorted(runs, key=lambda r: -r["threshold"])


def load_cf(stem):
    r = json.load(open(os.path.join(RES, stem + ".json")))
    pairs = np.load(os.path.join(RES, stem + "_deltas.npy")).mean(1)      # per-pair phi, (pairs, players)
    return r, pairs


def cf_auc(labels, phi, universe, gt):
    idx = [labels.index(u) for u in universe]
    fpr, tpr = ranking_roc_points(np.abs(phi[idx]), [u in gt for u in universe])
    return roc_auc_acdc_style(fpr, tpr)


def bootstrap_auc(labels, pairs, universe, gt, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = [cf_auc(labels, pairs[rng.integers(0, len(pairs), len(pairs))].mean(0), universe, gt)[0] for _ in range(n)]
    return [float(x) for x in np.percentile(aucs, [2.5, 97.5])]


def reproduction(metric, runs):
    """Our node TPR / FPR vs the released point at each threshold both have."""
    rel = json.load(open(os.path.join(HERE, "acdc_released", f"acdc-ioi-{metric}-False-0.json")))
    rel = rel["trained"]["random_ablation"]["ioi"][metric]["ACDC"]
    released = {round(float(s), 5): (x, y) for s, x, y in zip(rel["score"], rel["node_fpr"], rel["node_tpr"])
                if np.isfinite(s)}
    rows = []
    for r in runs:
        ns = r["acdc_node_stats"]
        ours = (ns["false positive"] / (ns["false positive"] + ns["true negative"]),
                ns["true positive"] / (ns["true positive"] + ns["false negative"]))
        theirs = released.get(round(r["threshold"], 5))
        rows.append({"threshold": r["threshold"], "ours_fpr": ours[0], "ours_tpr": ours[1],
                     "released_fpr": theirs and theirs[0], "released_tpr": theirs and theirs[1]})
    both = [w for w in rows if w["released_fpr"] is not None]
    ours_auc = roc_auc_acdc_style([w["ours_fpr"] for w in both], [w["ours_tpr"] for w in both])[0] if both else None
    rel_auc = roc_auc_acdc_style([w["released_fpr"] for w in both], [w["released_tpr"] for w in both])[0] if both else None
    full_auc = roc_auc_acdc_style([x for x, _ in released.values()], [y for _, y in released.values()])[0]
    return {"rows": rows, "n_thresholds_compared": len(both), "node_auc_ours_same_thresholds": ours_auc,
            "node_auc_released_same_thresholds": rel_auc, "node_auc_released_all_thresholds": full_auc,
            "max_abs_diff": max([max(abs(w["ours_fpr"] - w["released_fpr"]), abs(w["ours_tpr"] - w["released_tpr"]))
                                 for w in both], default=None)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=10, help="CF Shapley samples per component of the runs to compare")
    p.add_argument("--device", default=ioi.default_device())
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--acdc-dir", default=os.path.join(RES, "acdc_h100"),
                   help="folder of ACDC results (<acdc-dir>/<metric>/threshold_*.json)")
    p.add_argument("--out-dir", default=os.path.join(RES, "compare"))
    p.add_argument("--skip-faithfulness", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t.set_grad_enabled(False)

    gt_heads = ioi.ground_truth_heads()
    head_r, head_pairs = load_cf(f"cf_shapley_m{a.m}")
    qkv_r, qkv_pairs = load_cf(f"cf_shapley_qkv_m{a.m}")
    gt_inputs = set(qkv_r["path_ground_truth"])
    acdc = {m: load_acdc(m, a.acdc_dir) for m in METRICS}
    out = {"m": a.m, "ground_truth": {"heads": len(gt_heads), "head_inputs": len(gt_inputs)}}

    # 1. Reproduction of ACDC's published node points.
    out["reproduction"] = {m: reproduction(m, acdc[m]) for m in METRICS if acdc[m]}

    # 2. ROC at both levels.
    roc = {}
    for level, universe, gt, cf_r, cf_pairs, acdc_key in (
            ("heads", HEADS, gt_heads, head_r, head_pairs, "heads"),
            ("head_inputs", INPUTS, gt_inputs, qkv_r, qkv_pairs, "head_inputs")):
        labels, phi = cf_r["players"], np.array(cf_r["phi"])
        auc, pts = cf_auc(labels, phi, universe, gt)
        roc[level] = {"CF Shapley": {"auc": auc, "ci95": bootstrap_auc(labels, cf_pairs, universe, gt, a.n_bootstrap),
                                     "points": pts}}
        for m in METRICS:
            if acdc[m]:
                fpr, tpr = zip(*[rate(r[acdc_key], gt, universe) for r in acdc[m]])
                auc, pts = roc_auc_acdc_style(fpr, tpr)
                roc[level][f"ACDC ({m})"] = {"auc": auc, "points": pts, "n_thresholds": len(acdc[m])}
    # Secondary: the q/k/v run rolled up to heads (sum of |phi_q|, |phi_k|, |phi_v|).
    qphi = dict(zip(qkv_r["players"], np.abs(qkv_r["phi"])))
    fpr, tpr = ranking_roc_points([sum(qphi[f"{h}.{c}"] for c in "qkv") for h in HEADS], [h in gt_heads for h in HEADS])
    auc, pts = roc_auc_acdc_style(fpr, tpr)
    roc["heads"]["CF Shapley, q/k/v run summed per head"] = {"auc": auc, "points": pts}
    out["roc"] = roc

    # 3. Faithfulness on the test prompts.
    if not a.skip_faithfulness:
        model = ioi.load_model(a.device)
        model.set_use_attn_result(False)
        test = ioi.get_data("test")
        ev = CircuitEvaluator(model, test.clean.to(a.device), test.corrupt.to(a.device), test.io, test.s)
        mlps = [f"MLP{l}" for l in range(12)]
        faith = {"full_model_logit_diff": float(ev.full_ld.mean()), "heads": {}, "head_inputs": {}}
        faith["heads"]["Wang et al. heads + all MLPs"] = [ev.summary(gt_heads | set(mlps))]
        faith["heads"]["Wang et al. heads only"] = [ev.summary(gt_heads)]
        faith["head_inputs"]["Wang et al. inputs + all MLPs"] = [ev.summary(gt_inputs | set(mlps))]
        for level, cf_r, step in (("heads", head_r, 1), ("head_inputs", qkv_r, 3)):
            order = [cf_r["players"][i] for i in np.argsort(-np.abs(cf_r["phi"]))]
            faith[level]["CF Shapley"] = [ev.summary(order[:k]) for k in range(0, len(order) + 1, step)]
            for m in METRICS:
                if acdc[m]:
                    key = "heads" if level == "heads" else "head_inputs"
                    faith[level][f"ACDC ({m})"] = [{**ev.summary(set(r[key]) | set(r["mlps"])),
                                                    "threshold": r["threshold"]} for r in acdc[m]]
        out["faithfulness"] = faith

    # 4. Cost.
    out["cost"] = {
        "CF Shapley, heads": {"forward_passes": head_r["n_passes"], "runtime_s": head_r["runtime_s"]},
        "CF Shapley, q/k/v": {"forward_passes": qkv_r["n_passes"], "runtime_s": qkv_r["runtime_s"]},
        **{f"ACDC ({m})": {"metric_evals": sum(r["n_metric_evals"] for r in acdc[m]),
                           "runtime_s": round(sum(r["runtime_s"] for r in acdc[m]), 1), "n_thresholds": len(acdc[m])}
           for m in METRICS if acdc[m]},
    }

    with open(os.path.join(a.out_dir, "compare.json"), "w") as f:
        json.dump(out, f, indent=1)
    plot(out, a.out_dir)
    write_summary(out, a.out_dir)
    print(open(os.path.join(a.out_dir, "summary.md")).read())


# ---- figures and summary ----------------------------------------------------------------------------------

INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {"CF Shapley": dict(color="#1baf7a", ls="-"),
         "CF Shapley, q/k/v run summed per head": dict(color="#1baf7a", ls=":"),
         "ACDC (logit_diff)": dict(color="#2a78d6", ls="--", marker="o"),
         "ACDC (kl_div)": dict(color="#eb6834", ls="--", marker="s"),
         "Wang et al. heads + all MLPs": dict(color=INK, marker="*"),
         "Wang et al. heads only": dict(color=MUTED, marker="X"),
         "Wang et al. inputs + all MLPs": dict(color=INK, marker="*")}


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF})
    return plt


def style_axes(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def plot(out, out_dir):
    plt = setup_plt()
    titles = {"heads": "Heads (26 of 144 in Wang et al.'s circuit)",
              "head_inputs": "Head inputs q/k/v (74 of 432 in ACDC's encoding of the circuit)"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    for ax, level in zip(axes, ("heads", "head_inputs")):
        for name, r in out["roc"][level].items():
            st = STYLE[name]
            xs, ys = zip(*r["points"])
            ci = f" [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" if "ci95" in r else ""
            ax.step(xs, ys, where="post", lw=2, color=st["color"], ls=st["ls"], label=f"{name}: AUC {r['auc']:.3f}{ci}")
            if "marker" in st:
                ax.plot(xs, ys, ls="none", marker=st["marker"], ms=5, color=st["color"], mec=SURF, mew=1)
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="False positive rate", ylabel="True positive rate")
        ax.set_aspect("equal")
        ax.set_title(titles[level], fontsize=10, color=INK, loc="left")
        ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
        style_axes(ax)
    fig.suptitle("IOI, GPT-2 small: recovery of Wang et al.'s circuit (pessimistic AUC after ACDC's Pareto filter)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc.png"), dpi=150)

    if "faithfulness" not in out:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex="col")
    for col, level in enumerate(("heads", "head_inputs")):
        for name, pts in out["faithfulness"][level].items():
            st = STYLE[name]
            pts = sorted(pts, key=lambda r: r["size"])
            xs = [r["size"] for r in pts]
            for row, key in enumerate(("ld_recovered", "kl")):
                ax = axes[row, col]
                if len(pts) == 1:
                    ax.plot(xs, [pts[0][key]], ls="none", marker=st["marker"], ms=11, color=st["color"], label=name)
                else:
                    ax.plot(xs, [r[key] for r in pts], lw=2, color=st["color"], ls=st.get("ls", "-"),
                            marker=st.get("marker"), ms=4, label=name)
        axes[0, col].set_title("Circuits of whole heads" if level == "heads" else "Circuits of single head inputs",
                               fontsize=10, color=INK, loc="left")
        axes[0, col].set_ylabel("Logit difference recovered (test prompts)")
        axes[1, col].set_ylabel("KL(full model || circuit), test prompts")
        axes[1, col].set_xlabel("Circuit size (heads + MLPs)" if level == "heads"
                                else "Circuit size (head inputs + MLPs)")
        axes[1, col].set_yscale("symlog", linthresh=0.01)
        for row in range(2):
            style_axes(axes[row, col])
        axes[0, col].axhline(1, color=GRID, lw=1)
        axes[0, col].legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Faithfulness on the 100 held-out test prompts (everything outside the circuit resample-ablated)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "faithfulness.png"), dpi=150)


def write_summary(out, out_dir):
    L = [f"# IOI, GPT-2 small: ACDC vs CF Shapley (m = {out['m']})", ""]
    if out["reproduction"]:
        L += ["## Reproduction of ACDC's published node points", "",
              "| metric | thresholds compared | max \\|Δ\\| in TPR/FPR | node AUC, ours | node AUC, released (same thresholds) | released (all) |",
              "|---|---|---|---|---|---|"]
        for m, r in out["reproduction"].items():
            f = lambda x: "–" if x is None else f"{x:.3f}"
            L.append(f"| {m} | {r['n_thresholds_compared']} | {f(r['max_abs_diff'])} | {f(r['node_auc_ours_same_thresholds'])} "
                     f"| {f(r['node_auc_released_same_thresholds'])} | {f(r['node_auc_released_all_thresholds'])} |")
        L.append("")
    L += ["## Recovery of Wang et al.'s circuit (pessimistic AUC)", "", "| method | heads (26/144) | head inputs (74/432) |",
          "|---|---|---|"]
    names = list(dict.fromkeys(list(out["roc"]["heads"]) + list(out["roc"]["head_inputs"])))
    for n in names:
        cells = []
        for level in ("heads", "head_inputs"):
            r = out["roc"][level].get(n)
            cells.append("–" if r is None else f"{r['auc']:.3f}" + (f" [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" if "ci95" in r else ""))
        L.append(f"| {n} | {cells[0]} | {cells[1]} |")
    L.append("")
    if "faithfulness" in out:
        fa = out["faithfulness"]
        L += [f"## Faithfulness on test prompts (full model logit difference {fa['full_model_logit_diff']:.3f})", "",
              "Smallest circuit recovering at least 90% of the logit difference:", "", "| method | heads | head inputs |",
              "|---|---|---|"]
        for n in dict.fromkeys(list(fa["heads"]) + list(fa["head_inputs"])):
            cells = []
            for level in ("heads", "head_inputs"):
                pts = fa[level].get(n)
                if pts is None:
                    cells.append("–")
                    continue
                ok = [r for r in pts if r["ld_recovered"] >= 0.9]
                cells.append(f"{min(ok, key=lambda r: r['size'])['size']} components" if ok
                             else f"none (best {max(r['ld_recovered'] for r in pts):.2f})")
            L.append(f"| {n} | {cells[0]} | {cells[1]} |")
        L.append("")
    L += ["## Cost", "", "| run | forward passes / metric evaluations | wall time (s) |", "|---|---|---|"]
    for n, c in out["cost"].items():
        L.append(f"| {n} | {c.get('forward_passes', c.get('metric_evals'))} | {c['runtime_s']} |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
