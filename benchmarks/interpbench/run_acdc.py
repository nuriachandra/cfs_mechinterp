#!/usr/bin/env python
"""Run ACDC on InterpBench through the upstream CLI, unmodified: third_party/InterpBench/circuits-benchmark/main.py.

ACDC itself lives upstream (circuits_benchmark/commands/algorithms/acdc.py, AutoCircuit-based); see
methods/acdc/README.md. This wrapper only replaces get_default_output_dir() at runtime (no repo edit), so the
upstream HF loader caches models in benchmarks/interpbench/hf_cache, shared with the CF Shapley runs.

One (case, threshold) point:
  run_acdc.py run acdc -i <case> --interp-bench -d cpu -t <th> --torch-num-threads 4 --seed 1234 \
      --data-size 1000 --abs-value-threshold -o <out dir>
Success = <out dir>/acdc/<case>/interp_bench/threshold_<th>/result.pkl exists (upstream run() swallows exceptions).
Usage: run_acdc.py <args to main.py...>
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.join(ROOT, "third_party", "InterpBench", "circuits-benchmark")  # the clone installed in the env

from circuits_benchmark.utils import project_paths  # noqa: E402

project_paths.get_default_output_dir = lambda: HERE  # -> HF cache at HERE/hf_cache

sys.path.insert(0, REPO)
sys.argv = [os.path.join(REPO, "main.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
