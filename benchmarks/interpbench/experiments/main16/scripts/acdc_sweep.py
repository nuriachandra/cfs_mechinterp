#!/usr/bin/env python
"""Resumable ACDC sweep on the main-16 InterpBench SIIT models (cases 3 and 13 reused from the pilot,
experiments/pilot_cases_3_13/acdc/).

Same settings as the pilot sweep.py: benchmarks/interpbench/run_acdc.py run acdc -i <case> --interp-bench -d cpu -t <th>
--seed 1234 --data-size 1000 --abs-value-threshold (no effect at HEAD), metric chosen by the code (mse/kl_div).
Each (case, threshold) in its own process and -o dir; success = result.pkl exists (run() swallows exceptions).
Usage: acdc_sweep.py [--primary-only] [--cases 4 8 ...] [--outroot results/acdc]
"""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BENCH, CASES, HERE, PILOT  # noqa: E402
from benchmarks.interpbench.interpbench import ACDC_THRESHOLDS as THRESHOLDS  # noqa: E402

PRIMARY = 0.01


def run_one(case, th, outroot, threads):
    out = os.path.join(outroot, f"case_{case}", f"t_{th}")
    result = os.path.join(out, "acdc", case, "interp_bench", f"threshold_{th}", "result.pkl")
    status_file = os.path.join(out, "status.json")
    if os.path.exists(result) and os.path.exists(os.path.join(out, "final_circuit.pkl")) and os.path.exists(status_file):
        return case, th, "skip", 0.0
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, os.path.join(BENCH, "run_acdc.py"), "run", "acdc",
           "-i", case, "--interp-bench", "-d", "cpu", "-t", str(th),
           "--torch-num-threads", str(threads), "--seed", "1234",
           "--data-size", "1000", "--abs-value-threshold", "-o", out]
    env = dict(os.environ, WANDB_MODE="disabled", OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="false")
    t0 = time.time()
    os.makedirs(os.path.join(HERE, "logs", "acdc"), exist_ok=True)
    log = os.path.join(HERE, "logs", "acdc", f"{os.path.basename(outroot)}_case{case}_t{th}.log")
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    ok = os.path.exists(result) and os.path.exists(os.path.join(out, "final_circuit.pkl"))
    rt = time.time() - t0
    json.dump({"case": case, "threshold": th, "returncode": rc, "runtime_s": rt,
               "status": "ok" if ok else "failed", "log": log, "cmd": cmd},
              open(status_file, "w"), indent=1)
    return case, th, "ok" if ok else f"FAILED rc={rc}", rt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="*", default=[c for c in CASES if c not in PILOT])
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--outroot", default=os.path.join(HERE, "results", "acdc"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    ths = [PRIMARY] if a.primary_only else THRESHOLDS
    # primary threshold first so that it is done even if the grid is interrupted
    jobs = [(c, PRIMARY) for c in a.cases] + [(c, th) for c in a.cases for th in ths if th != PRIMARY]
    start = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, c, th, a.outroot, a.threads) for c, th in jobs]
        for f in cf.as_completed(futs):
            c, th, st, rt = f.result()
            print(f"[{time.time() - start:7.0f}s] case {c} t={th} {st} ({rt:.1f}s)", flush=True)
