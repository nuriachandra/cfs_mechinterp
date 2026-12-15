#!/usr/bin/env python
"""Run Edge Attribution Patching (methods/eap) on IOI in GPT-2 small: the EAP score of every edge of ACDC's
q/k/v-split graph (32,923 edges), with the logit difference IO - S at the last position as the metric, averaged over
the 100 ABC validation pairs (the same prompts as ACDC and CF Shapley).

Score > 0: patching the edge to its corrupted value is estimated to raise the logit difference.
Writes <out-dir>/eap_logit_diff.json: every edge (receiver, receiver index, sender, sender index, kind) and its
signed score, plus run time and passes. Circuits (top-k edges by |score|) are read off in compare.py.
Usage: run_eap.py [--n-pairs 100] [--batch-size 25] [--device cuda]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
from benchmarks.ioi_gpt2_small import ioi_gpt2_small as ioi  # noqa: E402
from methods.cf_shapley.cf_shapley import logit_diff  # noqa: E402
from methods.eap import eap  # noqa: E402


def logit_diff_metric(io, s):
    """The metric for EAP: per prompt, logit of IO minus logit of S at the last position."""
    def metric(logits, pair_index):
        rows = pair_index.cpu()
        return logit_diff(logits, io[rows].to(logits.device), s[rows].to(logits.device))
    return metric


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-pairs", type=int, default=ioi.N_EXAMPLES)
    p.add_argument("--batch-size", type=int, default=25, help="prompt pairs per forward/backward pass")
    p.add_argument("--device", default=ioi.default_device())
    p.add_argument("--out-dir", default=os.path.join(HERE, "results", "eap"))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    model = ioi.load_model(a.device)
    data = ioi.get_data("validation")
    clean, corrupt = data.clean[:a.n_pairs].to(a.device), data.corrupt[:a.n_pairs].to(a.device)
    start = time.time()
    r = eap.edge_attribution_scores(model, clean, corrupt, logit_diff_metric(data.io, data.s), batch_size=a.batch_size)
    runtime = time.time() - start

    res = {
        "method": "EAP (Syed et al. 2023), reimplemented in methods/eap", "metric": "logit difference IO - S, last position",
        "score": "mean over pairs of (corrupt - clean) . dL/d(edge) at the clean input; > 0 means patching raises L",
        "n_pairs": r["n_pairs"], "batch_size": a.batch_size, "device": a.device, "runtime_s": round(runtime, 2),
        "n_forward": r["n_forward"], "n_backward": r["n_backward"],
        "edges": [[e.receiver, list(e.receiver_index), e.sender, list(e.sender_index), e.kind] for e in r["edges"]],
        "scores": r["scores"].tolist(),
    }
    path = os.path.join(a.out_dir, "eap_logit_diff.json")
    with open(path, "w") as f:
        json.dump(res, f)

    lab = lambda name, idx: name + (f"[{idx[2]}]" if len(idx) == 3 else "")
    order = np.argsort(-np.abs(r["scores"]))
    print(f"{len(r['edges'])} edges scored on {r['n_pairs']} pairs in {runtime:.1f} s "
          f"({r['n_forward']} forward, {r['n_backward']} backward passes)")
    print("Top 20 edges by |score|:")
    for i in order[:20]:
        e = r["edges"][i]
        print(f"  {r['scores'][i]: .4f}  {lab(e.sender, e.sender_index):30s} -> {lab(e.receiver, e.receiver_index)}")
    print("wrote", path)


if __name__ == "__main__":
    main()
