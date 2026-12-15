#!/usr/bin/env python
"""Run ACDC on IOI in GPT-2 small over a threshold grid, with Conmy et al.'s original implementation (the installed
`acdc` package, TLACDCExperiment, unmodified), the code behind the paper's published IOI points.

Same settings as the paper's IOI runs (acdc/main.py, experiments/launch_spreadsheet.py): ACDC's 100 validation
prompts and ABC corruptions, resample ablation, reverse-topological sweep. Each threshold is one run, saved as
<out-dir>/<metric>/threshold_<t>.json with:
  edges           every kept edge (child, child index, parent, parent index), ACDC's own output
  heads, mlps     components touched by a kept edge (evaluation.components.component_of: the same head-level
                  reading used for ACDC on every other benchmark)
  head_inputs     q / k / v inputs kept: their own edge into the head is kept (acdc_head_inputs)
  acdc_node_stats, acdc_edge_stats   ACDC's own node and edge confusion counts against Wang et al.'s circuit
                  (acdc.acdc_utils.get_node_stats / get_edge_stats), to check the published points reproduce
  n_metric_evals, runtime_s
Runs already on disk are skipped, so the script can be stopped and restarted.

Usage: run_acdc.py --metric kl_div [--thresholds ...] [--device mps]
"""
import argparse
import json
import os
import sys
import time
from copy import deepcopy

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
from acdc.acdc_utils import get_edge_stats, get_node_stats  # noqa: E402
from acdc.ioi.utils import get_all_ioi_things, get_ioi_true_edges  # noqa: E402
from acdc.TLACDCCorrespondence import TLACDCCorrespondence  # noqa: E402
from acdc.TLACDCEdge import EdgeType  # noqa: E402
import acdc.TLACDCExperiment as acdc_experiment  # noqa: E402
from acdc.TLACDCExperiment import TLACDCExperiment  # noqa: E402

from benchmarks.ioi_gpt2_small import ioi_gpt2_small as ioi  # noqa: E402
from evaluation.components import component_of, head_input_of  # noqa: E402

# The paper's IOI threshold grids (acdc/experiments/launch_spreadsheet.py).
THRESHOLDS = {"kl_div": [float(x) for x in 10 ** np.linspace(-6, 0, 31)],
              "logit_diff": [float(x) for x in 10 ** np.linspace(-4, 0, 21)]}


# ACDC draws the whole graph to an image after every node it processes; that is plotting only, so it is turned off.
acdc_experiment.show = lambda *args, **kwargs: None


def node_label(name, index):
    """ACDC node (hook name, index tuple) as the node string component_of / head_input_of read."""
    head = index[2] if len(index) > 2 else None
    return f"{name}[{head}]" if head is not None else name


def acdc_head_inputs(edges):
    """Head inputs L{l}H{h}.q / .k / .v that an ACDC circuit keeps: those whose own edge into the head
    (blocks.L.hook_q_input[h] -> blocks.L.attn.hook_q[h]) is kept, or with a kept edge coming in from another
    component. Keeping the first means patching that whole input changes the metric."""
    kept = set()
    for child, child_idx, parent, parent_idx in edges:
        for name, idx in ((child, child_idx), (parent, parent_idx)):
            # The input node itself (hook_q_input), on either end of a kept edge.
            if (label := head_input_of(node_label(name, tuple(idx)))) is not None:
                kept.add(label)
    return sorted(kept)


def corr_with_edges(model, present):
    """A fresh ACDC graph of the model with exactly the edges in `present` (keys (child, child index, parent,
    parent index), indices as tuples) marked present. ACDC's own ROC code scores runs this way."""
    corr = TLACDCCorrespondence.setup_from_model(model)
    for key, edge in corr.edge_dict().items():
        edge.present = (key[0], key[1].hashable_tuple, key[2], key[3].hashable_tuple) in present
    return corr


def ground_truth_corr(model):
    """Wang et al.'s circuit as an ACDC graph (the paper's canonical_circuit_subgraph)."""
    return corr_with_edges(model, set(get_ioi_true_edges(model)))


def run_one(things, metric, threshold, device):
    model = things.tl_model
    model.reset_hooks()
    exp = TLACDCExperiment(
        model=model, threshold=threshold, using_wandb=False, zero_ablation=False, abs_value_threshold=False,
        ds=things.validation_data, ref_ds=things.validation_patch_data, metric=things.validation_metric,
        second_metric=None, verbose=False, indices_mode="normal", names_mode="normal",
        corrupted_cache_cpu=device == "cpu", online_cache_cpu=device == "cpu", hook_verbose=False,
        add_sender_hooks=True, use_pos_embed=False, add_receiver_hooks=False, remove_redundant=False,
        show_full_index=False, images_output_dir=os.devnull)
    n_evals = [0]
    update = exp.update_cur_metric

    def counted(*args, **kwargs):
        n_evals[0] += 1
        return update(*args, **kwargs)

    exp.update_cur_metric = counted
    start = time.time()
    while exp.current_node is not None:
        exp.step(testing=False)
    return exp, n_evals[0], time.time() - start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", choices=sorted(THRESHOLDS), required=True)
    p.add_argument("--thresholds", type=float, nargs="*", default=None, help="default: the paper's grid")
    p.add_argument("--device", default=ioi.default_device())
    p.add_argument("--out-dir", default=os.path.join(HERE, "results", "acdc"))
    a = p.parse_args()
    out_dir = os.path.join(a.out_dir, a.metric)
    os.makedirs(out_dir, exist_ok=True)

    t.set_grad_enabled(False)
    things = get_all_ioi_things(num_examples=ioi.N_EXAMPLES, device=a.device, metric_name=a.metric)
    data = ioi.get_data("validation")       # the adapter's prompts must be ACDC's
    assert t.equal(things.validation_data.cpu(), data.clean) and t.equal(things.validation_patch_data.cpu(), data.corrupt)
    gt_corr = ground_truth_corr(things.tl_model)

    for th in sorted(a.thresholds or THRESHOLDS[a.metric], reverse=True):    # large thresholds are fast
        path = os.path.join(out_dir, f"threshold_{th:.6g}.json")
        if os.path.exists(path):
            print("exists, skipping:", path)
            continue
        exp, n_evals, runtime = run_one(things, a.metric, th, a.device)
        edges = [(k[0], list(k[1].hashable_tuple), k[2], list(k[3].hashable_tuple))
                 for k, e in exp.corr.edge_dict().items() if e.present and e.edge_type != EdgeType.PLACEHOLDER]
        recovered = corr_with_edges(things.tl_model, {(c, tuple(ci), p, tuple(pi)) for c, ci, p, pi in edges})
        touched = {node_label(c, tuple(ci)) for c, ci, _, _ in edges} | {node_label(p, tuple(pi)) for _, _, p, pi in edges}
        components = {c for c in map(component_of, touched) if c is not None}
        res = {
            "method": "ACDC (Conmy et al. 2023, original implementation)", "metric": a.metric, "threshold": th,
            "device": a.device, "n_metric_evals": n_evals, "runtime_s": round(runtime, 1),
            "heads": sorted(c for c in components if not c.startswith("MLP")),
            "mlps": sorted(c for c in components if c.startswith("MLP")),
            "head_inputs": acdc_head_inputs(edges),
            "acdc_node_stats": get_node_stats(ground_truth=gt_corr, recovered=recovered),
            "acdc_edge_stats": get_edge_stats(ground_truth=gt_corr, recovered=recovered),
            "edges": edges,
        }
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, path)
        ns = res["acdc_node_stats"]
        print(f"{a.metric} threshold {th:.3g}: {len(edges)} edges, {len(res['heads'])} heads, "
              f"node TPR {ns['true positive'] / (ns['true positive'] + ns['false negative']):.3f} "
              f"FPR {ns['false positive'] / (ns['false positive'] + ns['true negative']):.3f}, "
              f"{n_evals} metric evals, {runtime:.0f} s", flush=True)
        del exp


if __name__ == "__main__":
    main()
