#!/usr/bin/env python
"""Resumable ACDC threshold sweep for the agreed cases (InterpBench SIIT weights only).

Each (case, threshold) runs in its own process and its own output dir:
  results/case_{c}/t_{th}/...
Reasons: prepare_output_dir rmtree's a finished point, final_circuit.pkl is written at
the top of the -o dir (would be overwritten across thresholds), and run() swallows
per-case exceptions, so success is judged by result.pkl existing, not by the exit code.
"""
import concurrent.futures as cf, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))  # benchmarks/interpbench
sys.path.insert(0, os.path.dirname(os.path.dirname(BENCH)))
from benchmarks.interpbench.interpbench import ACDC_THRESHOLDS as THRESHOLDS  # noqa: E402  (authors' grid)

CASES = ["3", "13"]
WORKERS = 3
THREADS = 4  # 3 workers x 4 threads = 12 of 14 cores

def run_one(case, th):
    out = os.path.join(HERE, "results", f"case_{case}", f"t_{th}")
    result = os.path.join(out, "acdc", case, "interp_bench", f"threshold_{th}", "result.pkl")
    status_file = os.path.join(out, "status.json")
    if os.path.exists(result) and os.path.exists(status_file):
        return case, th, "skip"
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, os.path.join(BENCH, "run_acdc.py"), "run", "acdc",
           "-i", case, "--interp-bench", "-d", "cpu", "-t", str(th),
           "--torch-num-threads", str(THREADS), "--seed", "1234",
           "--data-size", "1000", "--abs-value-threshold", "-o", out]
    env = dict(os.environ, WANDB_MODE="disabled", OMP_NUM_THREADS=str(THREADS),
               MKL_NUM_THREADS=str(THREADS), TOKENIZERS_PARALLELISM="false")
    t0 = time.time()
    log = os.path.join(HERE, "logs", f"run_case{case}_t{th}.log")
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    ok = os.path.exists(result)
    json.dump({"case": case, "threshold": th, "returncode": rc, "runtime_s": time.time() - t0,
               "status": "ok" if ok else "failed", "log": log, "cmd": cmd},
              open(status_file, "w"), indent=1)
    return case, th, "ok" if ok else f"FAILED rc={rc}"

if __name__ == "__main__":
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(run_one, c, t) for c in CASES for t in THRESHOLDS]
        for f in cf.as_completed(futs):
            print(*f.result(), flush=True)
