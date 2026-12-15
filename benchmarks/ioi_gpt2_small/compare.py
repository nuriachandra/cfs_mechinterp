#!/usr/bin/env python
"""Compare ACDC, EAP and CF Shapley on IOI in GPT-2 small, against Wang et al.'s circuit and by faithfulness.

Each method is scored from its own output, converted by one fixed rule:
  ACDC        a circuit per threshold. Heads: touched by a kept edge. Head inputs: their own edge into the head kept.
  EAP         the top-k edges by |score|, every k; heads and head inputs read off exactly as for ACDC.
  EAP-IG      the same, from EAP-IG's scores (m = 5; logit difference, and KL as EAP-IG-KL).
  CF Shapley  a ranking by |phi|. Heads: the whole-head run. Head inputs: the q/k/v run.

1. Reproduction check: our ACDC runs' node TPR / FPR against ACDC's released points, threshold by threshold.
2. ROC and pessimistic AUC (ACDC's procedure) at heads (26 of 144) and head inputs (74 of 432) for all methods,
   and, for the two edge methods (ACDC, EAP), at ACDC's own edge (1,041 of 32,923) and node (196 of 1,022) levels.
   CF Shapley AUCs get a 95% bootstrap interval over prompt pairs.
3. Faithfulness on the 100 test prompts (not used by any method), as in Hanna et al. (2024): every edge outside the
   circuit carries its corrupted value; normalized faithfulness (m - b') / (b - b') against circuit size, in edges,
   heads + MLPs, and q/k/v inputs + MLPs. Component circuits (CF Shapley) are the edge circuits that corrupt every
   edge into a dropped component.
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
from evaluation.components import all_components, component_of, head_input_of  # noqa: E402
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


def node_label(name, index):
    """ACDC node (hook name, index) as the string that component_of / head_input_of read."""
    return name + (f"[{index[2]}]" if len(index) == 3 else "")


def acdc_node(name, index):
    """The node ACDC's node statistics count for an edge endpoint (acdc_utils.filter_nodes): a head's q/k/v input
    becomes blocks.L.hook_q (without .attn), MLP inputs are dropped."""
    if name.endswith("hook_mlp_in"):
        return None
    for x in "qkv":
        name = name.replace(f"hook_{x}_input", f"hook_{x}")
    return (name, tuple(index))


def edge_labels(edge):
    """Everything an edge (receiver, receiver index, sender, sender index) touches, at each level we score."""
    ends = [(edge[0], edge[1]), (edge[2], edge[3])]
    return {"heads": {c for n, i in ends if (c := component_of(node_label(n, i))) and not c.startswith("MLP")},
            "mlps": {c for n, i in ends if (c := component_of(node_label(n, i))) and c.startswith("MLP")},
            "head_inputs": {h for n, i in ends if (h := head_input_of(node_label(n, i)))},
            "acdc_nodes": {a for n, i in ends if (a := acdc_node(n, i))}}


def load_eap(path):
    """An edge-scoring run's (EAP, EAP-IG) signed edge scores, and for every label (head, MLP, head input, ACDC node) the smallest k at which the
    top-k edges by |score| touch it. Top-k circuits are nested, so these ranks give every k's circuit."""
    from methods.eap.eap import entry_ranks
    r = json.load(open(path))
    edges = [(e[0], tuple(e[1]), e[2], tuple(e[3])) for e in r["edges"]]
    labels = [edge_labels(e) for e in edges]
    ranks = {level: entry_ranks(list(range(len(edges))), r["scores"], lambda i, lv=level: labels[i][lv])
             for level in ("heads", "mlps", "head_inputs", "acdc_nodes")}
    return {"run": r, "edges": edges, "scores": np.array(r["scores"]), "ranks": ranks}


def eap_circuit(eap_r, k, level):
    """Components of EAP's top-k-edge circuit: heads + MLPs, or head inputs + MLPs."""
    inside = lambda lv: {c for c, kk in eap_r["ranks"][lv].items() if kk <= k}
    return inside(level) | inside("mlps")


def ranked_roc(rank_of, universe, gt):
    """ROC of including labels in order of rank (labels never included come last)."""
    worst = max(rank_of.values(), default=0) + 1
    return ranking_roc_points([-rank_of.get(u, worst) for u in universe], [u in gt for u in universe])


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
    p.add_argument("--m-qkv", type=int, default=None, help="samples per component of the q/k/v run (default: --m)")
    p.add_argument("--device", default=ioi.default_device())
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--acdc-dir", default=os.path.join(RES, "acdc_h100"),
                   help="folder of ACDC results (<acdc-dir>/<metric>/threshold_*.json)")
    p.add_argument("--eap", default=os.path.join(RES, "eap", "eap_logit_diff.json"), help="EAP scores (run_eap.py)")
    p.add_argument("--eap-ig", default=os.path.join(RES, "eap_ig", "eap_ig_logit_diff_m5.json"),
                   help="EAP-IG scores (run_eap.py --ig-steps 5)")
    p.add_argument("--eap-ig-kl", default=os.path.join(RES, "eap_ig", "eap_ig_kl_m5.json"),
                   help="EAP-IG-KL scores (run_eap.py --ig-steps 5 --metric kl)")
    p.add_argument("--cf-edges-restricted", default=os.path.join(RES, "cf_shapley_edges_restricted_m20.json"),
                   help="CF Shapley, restricted edge game (run_cf_shapley_edges.py --game restricted)")
    p.add_argument("--cf-edges-full", default=os.path.join(RES, "cf_shapley_edges_full_m10.json"),
                   help="CF Shapley, full edge game (run_cf_shapley_edges.py --game full)")
    p.add_argument("--out-dir", default=os.path.join(RES, "compare"))
    p.add_argument("--skip-faithfulness", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t.set_grad_enabled(False)

    gt_heads = ioi.ground_truth_heads()
    head_r, head_pairs = load_cf(f"cf_shapley_m{a.m}")
    qkv_r, qkv_pairs = load_cf(f"cf_shapley_qkv_m{a.m_qkv or a.m}")
    gt_inputs = set(qkv_r["path_ground_truth"])
    acdc = {m: load_acdc(m, a.acdc_dir) for m in METRICS}
    # Edge-scoring methods, each read off by the same top-k rule.
    # CF Shapley's edge games are edge rankings too (|phi|; in the restricted game, edges outside it rank last).
    eaps = {name: load_eap(path) for name, path in (("EAP", a.eap), ("EAP-IG", a.eap_ig), ("EAP-IG-KL", a.eap_ig_kl),
                                                    ("CF Shapley (edges, restricted)", a.cf_edges_restricted),
                                                    ("CF Shapley (edges, full)", a.cf_edges_full))
            if os.path.exists(path)}
    out = {"m": a.m, "m_qkv": a.m_qkv or a.m, "ground_truth": {"heads": len(gt_heads), "head_inputs": len(gt_inputs)}}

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
    for name, eap_r in eaps.items():
        for level, universe, gt in (("heads", HEADS, gt_heads), ("head_inputs", INPUTS, gt_inputs)):
            auc, pts = roc_auc_acdc_style(*ranked_roc(eap_r["ranks"][level], universe, gt))
            roc[level][name] = {"auc": auc, "points": pts}

    # ACDC's own edge and node levels, for the edge methods.
    if eaps:
        from acdc.ioi.utils import get_ioi_true_edges
        true_edges = set(get_ioi_true_edges(ioi.load_model("cpu")))
        all_edges = set(next(iter(eaps.values()))["edges"])
        assert all(set(r["edges"]) == all_edges for r in eaps.values())
        gt_edges = true_edges & all_edges                                   # without ACDC's placeholder edges
        all_nodes = set().union(*(edge_labels(e)["acdc_nodes"] for e in all_edges))
        gt_nodes = set().union(*(edge_labels(e)["acdc_nodes"] for e in gt_edges))
        assert (len(all_edges), len(gt_edges), len(all_nodes), len(gt_nodes)) == (32923, 1041, 1022, 196)
        out["ground_truth"].update({"acdc_edges": len(gt_edges), "acdc_nodes": len(gt_nodes)})
        roc["acdc_edges"], roc["acdc_nodes"] = {}, {}
        for name, eap_r in eaps.items():
            is_gt = [e in gt_edges for e in eap_r["edges"]]
            auc, pts = roc_auc_acdc_style(*ranking_roc_points(np.abs(eap_r["scores"]), is_gt))
            roc["acdc_edges"][name] = {"auc": auc, "points": pts}
            auc, pts = roc_auc_acdc_style(*ranked_roc(eap_r["ranks"]["acdc_nodes"], sorted(all_nodes), gt_nodes))
            roc["acdc_nodes"][name] = {"auc": auc, "points": pts}
        for m in METRICS:
            if acdc[m]:
                for level, key in (("acdc_edges", "acdc_edge_stats"), ("acdc_nodes", "acdc_node_stats")):
                    st = [r[key] for r in acdc[m]]
                    fpr = [x["false positive"] / (x["false positive"] + x["true negative"]) for x in st]
                    tpr = [x["true positive"] / (x["true positive"] + x["false negative"]) for x in st]
                    auc, pts = roc_auc_acdc_style(fpr, tpr)
                    roc[level][f"ACDC ({m})"] = {"auc": auc, "points": pts, "n_thresholds": len(acdc[m])}

    # Secondary: the q/k/v run rolled up to heads (sum of |phi_q|, |phi_k|, |phi_v|).
    qphi = dict(zip(qkv_r["players"], np.abs(qkv_r["phi"])))
    fpr, tpr = ranking_roc_points([sum(qphi[f"{h}.{c}"] for c in "qkv") for h in HEADS], [h in gt_heads for h in HEADS])
    auc, pts = roc_auc_acdc_style(fpr, tpr)
    roc["heads"]["CF Shapley, q/k/v run summed per head"] = {"auc": auc, "points": pts}
    out["roc"] = roc

    # 3. Faithfulness on the test prompts (Hanna et al. 2024, Sec. 2 and 4.2): every edge outside the circuit carries
    # its corrupted value; normalized faithfulness (m - b') / (b - b'), b = full model on clean, b' on corrupted.
    if not a.skip_faithfulness:
        from benchmarks.ioi_gpt2_small.run_eap import logit_diff_metric
        from evaluation.edge_faithfulness import EdgeCircuitEvaluator, component_circuit_edges
        model = ioi.load_model(a.device)
        test = ioi.get_data("test")
        ev = EdgeCircuitEvaluator(model, test.clean.to(a.device), test.corrupt.to(a.device),
                                  logit_diff_metric(test.io, test.s), batch_size=50)
        mlps = {f"MLP{l}" for l in range(12)}

        def sizes_of_edges(kept):
            lab = [edge_labels(e[:4]) for e in kept]
            heads_ = set().union(*(x["heads"] for x in lab)) if lab else set()
            mlps_ = set().union(*(x["mlps"] for x in lab)) if lab else set()
            inputs_ = set().union(*(x["head_inputs"] for x in lab)) if lab else set()
            return {"n_edges": len(kept), "n_heads_mlps": len(heads_ | mlps_), "n_inputs_mlps": len(inputs_ | mlps_)}

        def sizes_of_components(comps):
            heads_ = {c.split(".")[0] for c in comps if not c.startswith("MLP")}
            inputs_ = {c for c in comps if "." in c} | {f"{h}.{x}" for h in comps if h.startswith("L") and "." not in h
                                                        for x in "qkv"}
            m_ = {c for c in comps if c.startswith("MLP")}
            return {"n_heads_mlps": len(heads_ | m_), "n_inputs_mlps": len(inputs_ | m_)}

        def edge_point(kept, **extra):
            r = ev.evaluate(kept)
            return {"faithfulness": r["faithfulness"], "metric": r["metric"], **sizes_of_edges(kept), **extra}

        def component_point(comps, **extra):
            kept = component_circuit_edges(model, comps)
            r = ev.evaluate(kept)
            return {"faithfulness": r["faithfulness"], "metric": r["metric"], "n_edges": len(kept),
                    **sizes_of_components(comps), **extra}

        curves = {}
        from acdc.ioi.utils import get_ioi_true_edges
        edge_set = {e[:4] for e in ev.edges}
        wang_edges = [e for e in ev.edges if e[:4] in set(get_ioi_true_edges(model)) & edge_set]
        curves["Wang et al. edges (ACDC's encoding)"] = [edge_point(wang_edges)]
        curves["Wang et al. heads + all MLPs"] = [component_point(gt_heads | mlps)]
        for label, cf_r, ks in (("CF Shapley (whole heads)", head_r, range(0, 157)),
                                ("CF Shapley (q/k/v inputs)", qkv_r, range(0, 445, 4))):
            order = [cf_r["players"][i] for i in np.argsort(-np.abs(cf_r["phi"]))]
            curves[label] = [component_point(order[:k], k=k) for k in ks]
        for m in METRICS:
            if acdc[m]:
                curves[f"ACDC ({m})"] = [edge_point(r["edges"], threshold=r["threshold"]) for r in acdc[m]]
        for name, eap_r in eaps.items():
            order = np.argsort(-np.abs(eap_r["scores"]), kind="stable")
            ks = np.unique(np.r_[np.geomspace(1, len(order), 60).astype(int), [0]])
            curves[name] = [edge_point([eap_r["edges"][i] for i in order[:k]], k=int(k)) for k in ks]
        out["faithfulness"] = {"b_clean": ev.b, "b_corrupt": ev.b_corrupt, "curves": curves}

    # 4. Cost.
    out["cost"] = {
        "CF Shapley, heads": {"forward_passes": head_r["n_passes"], "runtime_s": head_r["runtime_s"]},
        "CF Shapley, q/k/v": {"forward_passes": qkv_r["n_passes"], "runtime_s": qkv_r["runtime_s"]},
        **{f"ACDC ({m})": {"metric_evals": sum(r["n_metric_evals"] for r in acdc[m]),
                           "runtime_s": round(sum(r["runtime_s"] for r in acdc[m]), 1), "n_thresholds": len(acdc[m])}
           for m in METRICS if acdc[m]},
        **{name: {"forward_passes": r["run"]["n_forward"], "backward_passes": r["run"]["n_backward"],
                  "runtime_s": r["run"]["runtime_s"]} for name, r in eaps.items()},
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
         "EAP": dict(color="#eda100", ls="-."),
         "EAP-IG": dict(color="#e87ba4", ls=(0, (6, 2))),
         "EAP-IG-KL": dict(color="#008300", ls=(0, (1, 1.5))),
         "Wang et al. heads + all MLPs": dict(color=INK, marker="*"),
         "Wang et al. heads only": dict(color=MUTED, marker="X"),
         "Wang et al. inputs + all MLPs": dict(color=INK, marker="*")}
STYLE.update({"CF Shapley (edges, restricted)": dict(color="#1baf7a", ls=(0, (3, 1, 1, 1))),
              "CF Shapley (edges, full)": dict(color="#1baf7a", ls=(0, (8, 2)))})
FAITH_STYLE = {"CF Shapley (whole heads)": dict(color="#1baf7a", ls="-"),
               "CF Shapley (q/k/v inputs)": dict(color="#1baf7a", ls="--"),
               "Wang et al. edges (ACDC's encoding)": dict(color=INK, marker="*"),
               "Wang et al. heads + all MLPs": dict(color=MUTED, marker="X")}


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
              "head_inputs": "Head inputs q/k/v (74 of 432 in ACDC's encoding of the circuit)",
              "acdc_edges": "ACDC's edges (1,041 of 32,923): edge methods only",
              "acdc_nodes": "ACDC's nodes (196 of 1,022): edge methods only"}
    levels = [lv for lv in titles if lv in out["roc"]]
    rows = (len(levels) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12.5, 6 * rows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(levels):]:
        ax.set_visible(False)
    for ax, level in zip(axes, levels):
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
    fa = out["faithfulness"]
    units = [("n_edges", "Edges in the circuit (of 32,923; log scale)"),
             ("n_heads_mlps", "Heads + MLPs in the circuit (of 156)"),
             ("n_inputs_mlps", "Head q/k/v inputs + MLPs in the circuit (of 444)")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, (key, xlabel) in zip(axes, units):
        for name, pts in fa["curves"].items():
            st = FAITH_STYLE.get(name, STYLE.get(name, {}))
            pts = sorted(pts, key=lambda r: r[key])
            xs, ys = [max(r[key], 1) if key == "n_edges" else r[key] for r in pts], [r["faithfulness"] for r in pts]
            if len(pts) == 1:
                ax.plot(xs, ys, ls="none", marker=st.get("marker", "*"), ms=11, color=st.get("color", INK), label=name)
            else:
                ax.plot(xs, ys, lw=1.8, color=st["color"], ls=st.get("ls", "-"), marker=st.get("marker"), ms=4,
                        label=name)
        ax.axhline(1, color=MUTED, lw=0.8, ls=":")
        ax.axhline(0, color=MUTED, lw=0.8, ls=":")
        if key == "n_edges":
            ax.set_xscale("log")
        ax.set_ylim(-0.6, 1.25)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized faithfulness (m − b′)/(b − b′)")
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("Faithfulness on 100 held-out IOI test prompts (Hanna et al. 2024): edges outside the circuit get their "
                 f"corrupted values; 1 = full model (logit difference b = {fa['b_clean']:.2f}), 0 = model on corrupted "
                 f"prompts (b′ = {fa['b_corrupt']:.2f})", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "faithfulness.png"), dpi=150)


def write_summary(out, out_dir):
    L = [f"# IOI, GPT-2 small: ACDC, EAP and CF Shapley (CF Shapley samples per component: whole heads "
         f"{out['m']}, q/k/v {out['m_qkv']})", ""]
    if out["reproduction"]:
        L += ["## Reproduction of ACDC's published node points", "",
              "| metric | thresholds compared | max \\|Δ\\| in TPR/FPR | node AUC, ours | node AUC, released (same thresholds) | released (all) |",
              "|---|---|---|---|---|---|"]
        for m, r in out["reproduction"].items():
            f = lambda x: "–" if x is None else f"{x:.3f}"
            L.append(f"| {m} | {r['n_thresholds_compared']} | {f(r['max_abs_diff'])} | {f(r['node_auc_ours_same_thresholds'])} "
                     f"| {f(r['node_auc_released_same_thresholds'])} | {f(r['node_auc_released_all_thresholds'])} |")
        L.append("")
    levels = [lv for lv in ("heads", "head_inputs", "acdc_edges", "acdc_nodes") if lv in out["roc"]]
    header = {"heads": "heads (26/144)", "head_inputs": "head inputs (74/432)", "acdc_edges": "ACDC edges (1041/32923)",
              "acdc_nodes": "ACDC nodes (196/1022)"}
    L += ["## Recovery of Wang et al.'s circuit: pessimistic ROC AUC (0 to 1, higher is better; 0.5 = random)", "",
          "Each column: ground-truth components / all components at that level. Brackets: 95% bootstrap interval "
          "over prompt pairs (CF Shapley only).", "",
          "| method | " + " | ".join(header[lv] for lv in levels) + " |", "|---" * (len(levels) + 1) + "|"]
    names = list(dict.fromkeys(n for lv in levels for n in out["roc"][lv]))
    for n in names:
        cells = []
        for level in levels:
            r = out["roc"][level].get(n)
            cells.append("–" if r is None else f"{r['auc']:.3f}" + (f" [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" if "ci95" in r else ""))
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L.append("")
    if "faithfulness" in out:
        fa = out["faithfulness"]
        units = [("n_edges", "edges (of 32,923)"), ("n_heads_mlps", "heads + MLPs (of 156)"),
                 ("n_inputs_mlps", "q/k/v inputs + MLPs (of 444)")]
        L += ["## Faithfulness on 100 held-out test prompts (Hanna et al. 2024, normalized: 1 = full model, "
              "0 = model on corrupted prompts)", "",
              f"Full model logit difference: b = {fa['b_clean']:.3f} (clean), b′ = {fa['b_corrupt']:.3f} (corrupted). "
              "Each cell: circuit size, in the column's unit, from which the circuit and every larger one in the method's "
              "sequence keeps normalized faithfulness ≥ 0.9; in brackets, the size at which it first reaches 0.9 (the "
              "curves are not monotonic). Fewer is better. Single circuits (Wang et al.): their faithfulness.", "",
              "| method | " + " | ".join(u for _, u in units) + " |", "|---" * (len(units) + 1) + "|"]
        for name, pts in fa["curves"].items():
            if len(pts) == 1:
                p = pts[0]
                L.append(f"| {name} | faithfulness {p['faithfulness']:.2f} at {p['n_edges']} edges, "
                         f"{p['n_heads_mlps']} heads + MLPs, {p['n_inputs_mlps']} q/k/v inputs + MLPs | | |")
                continue
            cells = []
            for key, _ in units:
                srt = sorted(pts, key=lambda r: r[key])
                first = next((r[key] for r in srt if r["faithfulness"] >= 0.9), None)
                stays = next((r[key] for i, r in enumerate(srt) if all(q["faithfulness"] >= 0.9 for q in srt[i:])), None)
                if first is None:
                    cells.append(f"never (best {max(r['faithfulness'] for r in srt):.2f})")
                else:
                    cells.append(f"{stays} ({first})" if stays is not None else f"not stable ({first})")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Cost", "", "| run | work (forward passes; ACDC: metric evaluations) | wall time (seconds) |",
          "|---|---|---|"]
    for n, c in out["cost"].items():
        L.append(f"| {n} | {c.get('forward_passes', c.get('metric_evals'))} | {c['runtime_s']} |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
