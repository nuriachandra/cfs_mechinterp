#!/usr/bin/env python
"""Resumable driver: exact node-level CF Shapley for every 2-layer main-16 case except case 3 (pilot reused).
Case 13 is re-run exactly (and checked against the pilot). Case 21 (20 players) is skipped, see estimate_cost.py.
Each case runs benchmarks/interpbench/run_cf_shapley.py in its own process; logs in logs/cf_shapley/.
Usage: cf_shapley_all.py [n_workers]
"""
import concurrent.futures as cf, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BENCH, HERE  # noqa: E402

CASES = ["13", "4", "8", "11", "18", "19", "20", "26", "29", "33", "34", "35", "36", "37"]
WORKERS, THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 3, 3
OUT_DIR = os.path.join(HERE, "results", "cf_shapley")


def run(case):
    if os.path.exists(os.path.join(OUT_DIR, f"case{case}.json")):
        return case, "skip"
    os.makedirs(os.path.join(HERE, "logs", "cf_shapley"), exist_ok=True)
    cmd = [sys.executable, os.path.join(BENCH, "run_cf_shapley.py"), "--case", case,
           "--pairing", "index", "--n-samples", "1000", "--threads", str(THREADS), "--out-dir", OUT_DIR]
    env = dict(os.environ, WANDB_MODE="disabled", OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS))
    with open(os.path.join(HERE, "logs", "cf_shapley", f"case{case}.log"), "w") as f:
        f.write(" ".join(cmd) + "\n"); f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    return case, f"rc={rc}"


if __name__ == "__main__":
    t0 = time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for c, st in ex.map(run, CASES):
            print(f"[{time.time() - t0:6.0f}s] case {c} {st}", flush=True)
