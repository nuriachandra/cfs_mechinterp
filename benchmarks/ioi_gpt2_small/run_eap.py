#!/usr/bin/env python
"""Run Edge Attribution Patching (methods/eap) on IOI in GPT-2 small: the EAP score of every edge of ACDC's
q/k/v-split graph (32,923 edges), with the logit difference IO - S at the last position as the metric, averaged over
the 100 ABC validation pairs (the same prompts as ACDC and CF Shapley).

Score > 0: patching the edge to its corrupted value is estimated to raise the logit difference.
Writes <out-dir>/eap_logit_diff.json: every edge (receiver, receiver index, sender, sender index, kind) and its
signed score, plus run time and passes. Circuits (top-k edges by |score|) are read off in compare.py.

With --ig-steps m: EAP-IG (Hanna et al. 2024, Eq. 3, k = 1..m), the gradient averaged over m runs on embeddings
blended from corrupted to clean. --metric kl (EAP-IG only) scores with the KL from the clean model's next-token
distribution instead of the logit difference (EAP-IG-KL). Writes results/eap_ig/eap_ig_{metric}_m{m}.json.
Usage: run_eap.py [--n-pairs 100] [--batch-size 25] [--device cuda] [--ig-steps 5] [--metric {logit_diff,kl}]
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
    p.add_argument("--ig-steps", type=int, default=None, help="EAP-IG with this many steps m (default: plain EAP)")
    p.add_argument("--metric", choices=("logit_diff", "kl"), default="logit_diff", help="kl needs --ig-steps")
    p.add_argument("--out-dir", default=None, help="default results/eap (EAP) or results/eap_ig (EAP-IG)")
    a = p.parse_args()
    if a.metric == "kl" and a.ig_steps is None:
        p.error("--metric kl needs --ig-steps (the KL and its gradient are zero at the clean input, so EAP gives 0)")
    a.out_dir = a.out_dir or os.path.join(HERE, "results", "eap" if a.ig_steps is None else "eap_ig")
    os.makedirs(a.out_dir, exist_ok=True)

    model = ioi.load_model(a.device)
    data = ioi.get_data("validation")
    clean, corrupt = data.clean[:a.n_pairs].to(a.device), data.corrupt[:a.n_pairs].to(a.device)
    start = time.time()
    if a.metric == "kl":
        with t.no_grad():   # the clean model's last-position logits, the KL's reference distribution
            ref = t.cat([model(clean[i:i + a.batch_size])[:, -1:] for i in range(0, len(clean), a.batch_size)])
        metric_fn = eap.kl_to_clean_metric(ref)
    else:
        metric_fn = logit_diff_metric(data.io, data.s)
    r = eap.edge_attribution_scores(model, clean, corrupt, metric_fn, batch_size=a.batch_size, ig_steps=a.ig_steps)
    runtime = time.time() - start

    if a.ig_steps is None:
        res = {"method": "EAP (Syed et al. 2023), reimplemented in methods/eap",
               "metric": "logit difference IO - S, last position",
               "score": "mean over pairs of (corrupt - clean) . dL/d(edge) at the clean input; > 0 means patching raises L"}
        path = os.path.join(a.out_dir, "eap_logit_diff.json")
    else:
        res = {"method": "EAP-IG (Hanna et al. 2024, Eq. 3), reimplemented in methods/eap",
               "metric": ("logit difference IO - S, last position" if a.metric == "logit_diff" else
                          "KL(clean model || model) of the next-token distribution at the last position"),
               "score": "mean over pairs of (corrupt - clean) . (1/m) sum_k dL/d(edge) on the embedding "
                        "z' + (k/m)(z - z'); > 0 means patching raises L",
               "ig_steps": a.ig_steps, "k_range": "1..m"}
        path = os.path.join(a.out_dir, f"eap_ig_{a.metric}_m{a.ig_steps}.json")
    res.update({
        "n_pairs": r["n_pairs"], "batch_size": a.batch_size, "device": a.device, "runtime_s": round(runtime, 2),
        "n_forward": r["n_forward"], "n_backward": r["n_backward"],
        "edges": [[e.receiver, list(e.receiver_index), e.sender, list(e.sender_index), e.kind] for e in r["edges"]],
        "scores": r["scores"].tolist(),
    })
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
