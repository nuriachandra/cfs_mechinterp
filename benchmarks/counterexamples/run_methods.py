#!/usr/bin/env python
"""Run ACDC and/or exact CF Shapley (L3 SVs) on a counterexample program, with the TracrBench runners' code.

Each program module in this folder exposes PROGRAM, VOCAB, MAX_SEQ_LEN and COMPILE_KWARGS. The case is compiled
with tb.build_case, inputs are full-length sequences sampled uniformly from the program's own VOCAB (as
tb.get_inputs does for TracrBench), and scoring/JSON output is run_acdc.run_case / run_cf_shapley.run_case
unchanged, so the JSON fields are identical to benchmarks/tracrbench/results/.

Writes <out-dir>/acdc/<case>.json (+ per-threshold circuits) and <out-dir>/cf_shapley/<case>.json (+ .npy files).
Usage: run_methods.py --case make_count_product [--method acdc|cf_shapley|both] [--n-samples 1000] [--overwrite]
       run_methods.py --case make_count_product --corrupt-token-prob b=0.5 [--clean-token-prob c=0.4 d=0.4]
"""
import argparse
import functools
import importlib
import os
import sys

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
import absl.logging  # noqa: E402

absl.logging.set_verbosity("error")
from benchmarks.tracrbench import run_acdc, run_cf_shapley  # noqa: E402
from benchmarks.tracrbench import tracrbench as tb  # noqa: E402

# Defaults of the TracrBench runners, so results are comparable.
ACDC_SEED, SHAPLEY_SEED = 1234, 0


def program_module(name: str):
    return importlib.import_module(f"benchmarks.counterexamples.{name}")


@functools.lru_cache(maxsize=None)
def load_case(name: str) -> tb.TracrBenchCase:
    mod = program_module(name)
    case = tb.build_case(name, mod.PROGRAM(), **mod.COMPILE_KWARGS)
    # TracrBenchCase.get_max_seq_len returns TracrBench's MAX_SEQ_LEN + 1; ACDC reads it as the input length.
    case.get_max_seq_len = lambda: mod.MAX_SEQ_LEN + 1
    return case


def sample_weighted(n: int, seed: int, length: int, vocab, token_prob: dict) -> list:
    """Like tb.sample_sequences, but tokens in `token_prob` get that per-token probability and the remaining
    tokens share the rest uniformly. (numpy draws differently once p= is passed, so get_inputs calls
    tb.sample_sequences itself when nothing is reweighted, keeping uniform runs identical to TracrBench's.)"""
    tokens = sorted(vocab)
    rest = [tok for tok in tokens if tok not in token_prob]
    left = 1.0 - sum(token_prob.values())
    assert set(token_prob) <= set(tokens) and left >= 0 and (rest or abs(left) < 1e-12), token_prob
    p = [token_prob[tok] if tok in token_prob else left / len(rest) for tok in tokens]
    return np.random.default_rng(seed).choice(tokens, size=(n, length), p=p).tolist()


def get_inputs(name: str, n_samples: int, pairing: str, seed: int, corrupt_token_prob: dict = None,
               clean_token_prob: dict = None):
    """Same as tb.get_inputs, but with the program's own VOCAB and MAX_SEQ_LEN. Clean and corrupted inputs are
    uniform unless clean_token_prob / corrupt_token_prob reweight some tokens (e.g. {"b": 0.5})."""
    mod, case = program_module(name), load_case(name)

    def sample(s, token_prob):
        if token_prob:
            return sample_weighted(n_samples, s, mod.MAX_SEQ_LEN, mod.VOCAB, token_prob)
        return tb.sample_sequences(n_samples, s, mod.MAX_SEQ_LEN, mod.VOCAB)

    clean = tb.encode(case.model, sample(seed, clean_token_prob))
    corrupt = tb.encode(case.model, sample(seed + 1, corrupt_token_prob))
    if pairing == "all":
        clean, corrupt = clean.repeat_interleave(len(corrupt), 0), corrupt.repeat(len(clean), 1)
    return case, clean, corrupt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, help="a program module in benchmarks/counterexamples/")
    p.add_argument("--method", choices=["acdc", "cf_shapley", "both"], default="both")
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=None, help="default: each runner's own (ACDC 1234, CF Shapley 0)")
    p.add_argument("--thresholds", type=float, nargs="*", default=tb.ACDC_THRESHOLDS)
    p.add_argument("--pairing", choices=["index", "all"], default="index", help="CF Shapley only")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--corrupt-token-prob", nargs="*", default=[], metavar="TOKEN=P",
                   help="per-token probability for corrupted inputs, e.g. b=0.5 (others share the rest uniformly)")
    p.add_argument("--clean-token-prob", nargs="*", default=[], metavar="TOKEN=P",
                   help="per-token probability for clean inputs, e.g. c=0.4 d=0.4 (others share the rest uniformly)")
    p.add_argument("--out-dir", default=None,
                   help="default: results/ for uniform inputs, else results/[clean_<TOKEN><P>...][_corrupt_...]/")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    t.set_num_threads(a.threads)

    parse = lambda pairs: {k: float(v) for k, v in (s.split("=") for s in pairs)}
    clean_token_prob, corrupt_token_prob = parse(a.clean_token_prob), parse(a.corrupt_token_prob)
    if a.out_dir is None:
        tag = lambda d: "_".join(f"{k}{v:g}" for k, v in sorted(d.items()))
        parts = [f"{side}_{tag(d)}" for side, d in (("clean", clean_token_prob), ("corrupt", corrupt_token_prob)) if d]
        a.out_dir = os.path.join(HERE, "results", "_".join(parts))

    if a.method in ("acdc", "both"):
        args = argparse.Namespace(**vars(a))
        args.seed = ACDC_SEED if a.seed is None else a.seed
        args.out_dir = os.path.join(a.out_dir, "acdc")
        os.makedirs(args.out_dir, exist_ok=True)
        run_acdc.run_case(a.case, args,
                          inputs=get_inputs(a.case, a.n_samples, "index", args.seed, corrupt_token_prob, clean_token_prob))

    if a.method in ("cf_shapley", "both"):
        args = argparse.Namespace(**vars(a))
        args.seed = SHAPLEY_SEED if a.seed is None else a.seed
        args.out_dir = os.path.join(a.out_dir, "cf_shapley")
        os.makedirs(args.out_dir, exist_ok=True)
        with t.no_grad():
            run_cf_shapley.run_case(a.case, args,
                                    inputs=get_inputs(a.case, a.n_samples, a.pairing, args.seed, corrupt_token_prob, clean_token_prob))


if __name__ == "__main__":
    main()
