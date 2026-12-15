#!/usr/bin/env python
"""Pre-check per case:
 repo vocab / max_seq_len (and min_seq_len, informational) vs HF benchmark_metadata.json.
 (The model-vs-repo-Tracr-program agreement check was dropped by the user's scope change; not computed.)
Writes results/precheck.json and results/precheck.csv.
"""
import json
import os
import sys

import pandas as pd
import torch as t
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CASES, HERE, HF_CACHE, load_case, load_hf, gt_nodes, player_labels, write_json  # noqa: E402

t.set_grad_enabled(False)
t.set_num_threads(4)

meta = json.load(open(hf_hub_download("cybershiptrooper/InterpBench", "benchmark_metadata.json", cache_dir=HF_CACHE)))
meta = {c["case_id"]: c for c in meta["cases"]}

rows = []
for cid in (sys.argv[1:] or CASES):
    case = load_case(cid)
    m = meta[cid]
    repo_vocab = sorted(case.get_vocab(), key=lambda v: (str(type(v)), v))
    hf_vocab = sorted(m["vocab"], key=lambda v: (str(type(v)), v))
    model, edges = load_hf(cid)
    categorical = model.cfg.d_vocab_out > 1
    x = case.get_clean_data(max_samples=1000).get_inputs()
    row = dict(
        case=cid,
        task="classification" if categorical else "regression",
        is_trivial=bool(case.is_trivial()),
        vocab_match=repo_vocab == hf_vocab,
        repo_vocab=str(repo_vocab), hf_vocab=str(hf_vocab),
        max_seq_len_repo=case.get_max_seq_len(), max_seq_len_hf=m["max_seq_len"],
        max_seq_len_match=case.get_max_seq_len() == m["max_seq_len"],
        min_seq_len_repo=case.get_min_seq_len(), min_seq_len_hf=m.get("min_seq_len"),
        hf_cfg_n_ctx=model.cfg.n_ctx, hf_cfg_d_vocab=model.cfg.d_vocab, hf_cfg_d_vocab_out=model.cfg.d_vocab_out,
        n_layers=model.cfg.n_layers, n_heads=model.cfg.n_heads,
        n_clean=len(x), n_unique_clean=len({tuple(r.tolist()) for r in x}),
        total_data_len=case.get_total_data_len(),
        gt_nodes=sorted(gt_nodes(edges)), n_gt_nodes=len(gt_nodes(edges)), n_players=len(player_labels(model)),
        n_gt_edges=len(edges),
    )
    row["inputs_valid"] = row["vocab_match"] and row["max_seq_len_match"]
    print({k: row[k] for k in ("case", "task", "is_trivial", "vocab_match", "max_seq_len_match",
                               "n_gt_nodes", "n_unique_clean")}, flush=True)
    rows.append(row)

out = os.path.join(HERE, "results", "precheck.json" if len(sys.argv) == 1 else "precheck_partial.json")
write_json(out, rows)
pd.DataFrame(rows).to_csv(out.replace(".json", ".csv"), index=False)
print("wrote", out)
