# ACDC

ACDC (Automatic Circuit DisCovery, Conmy et al. 2023) is not reimplemented here. We run the InterpBench authors'
AutoCircuit-based implementation, unmodified:

- Implementation: `third_party/InterpBench/circuits-benchmark/circuits_benchmark/commands/algorithms/acdc.py`
  (pruning in the `auto_circuit` package, `auto_circuit/prune_algos/ACDC.py`, installed in the `interpbench` env).
- Entry point on InterpBench: `benchmarks/interpbench/run_acdc.py` (wraps the upstream `main.py run acdc`).
- Metric: `mse` for regression cases, `kl_div` for classification (chosen by the upstream code).
- Threshold grid: `benchmarks/interpbench/interpbench.py:ACDC_THRESHOLDS` (the authors' 16-point grid).
- Scoring across thresholds: pessimistic ROC / AUC in `evaluation/metrics.py` (verbatim from the authors).

`--abs-value-threshold` has no effect at upstream HEAD 220791e; see
`benchmarks/interpbench/experiments/pilot_cases_3_13/acdc/summary.md` for this and other details.

To use ACDC on a new benchmark, call AutoCircuit directly from a `benchmarks/<name>/run_acdc.py`.
`benchmarks/tracrbench/run_acdc.py` does this: it calls the same upstream `ACDCRunner.run()` with its own compiled model
and inputs (the case object only needs `get_name()` and `get_max_seq_len()`).
