# causal_mech_interp

Circuit discovery with interpretability methods (ACDC, CF Shapley = counterfactual Shapley values, and future
methods), evaluated on benchmarks with known ground-truth circuits (InterpBench, TracrBench, and future benchmarks).

To run on another machine (e.g. a GPU server), see [SETUP.md](SETUP.md).

## Layout

```
methods/                 HOW: interpretability methods, benchmark-agnostic
  cf_shapley/            CF Shapley (counterfactual Shapley values): scm.py (paper reference impl.), cf_shapley.py
                         (network adaptation), shapley.py, tests/; paper-to-code notes in IMPLEMENTATION.md
  acdc/                  README only: ACDC is run from the upstream InterpBench code (third_party/)
evaluation/              SCORING: metrics.py (node AUROC, confusion, pessimistic ROC), components.py (TransformerLens
                         hook names -> L{l}H{h} / MLP{l} labels), benchmark-agnostic
benchmarks/              WHERE: one directory per benchmark/dataset
  tracrbench/            57 compiled Tracr transformers (TracrBench paper), ground truth read from the compiler
    tracrbench.py        adapter: compile a case, ground truth (nodes, RASP ops, edges), inputs
    run_cf_shapley.py    run CF Shapley on one case / all cases   <- entry points: run from here
    run_acdc.py          run ACDC (upstream AutoCircuit) over the threshold grid  <-
    programs/            the 57 reference RASP programs, verbatim from the release (fetch_programs.py)
    TRACRBENCH.md        every part of the code explained with quotes from the TracrBench and Tracr papers
    tests/               unit tests from the papers' examples + integration tests
  interpbench/
    interpbench.py       adapter: load model + ground truth + inputs for a case
    run_cf_shapley.py    run CF Shapley on one case        <- entry points: run from here
    run_acdc.py          run ACDC on one case/threshold    <-
    hf_cache/            HuggingFace models + edges.pkl (shared by all runs)
    experiments/         one directory per study (drivers, results, logs, write-ups)
      pilot_cases_3_13/  first ACDC + CF Shapley runs on cases 3 and 13
      main16/            ACDC vs CF Shapley on the 16 main SIIT models
third_party/InterpBench/ upstream clone (circuits_benchmark package, ACDC implementation); not edited
papers/                  reference papers
```

Rule of thumb: code in `methods/` and `evaluation/` never knows which benchmark it runs on. Everything that knows
about a specific benchmark (model loading, node naming, ground truth, which inputs to use) lives in
`benchmarks/<name>/`.

## Running

All commands use the `interpbench` conda env (`/Users/alina/miniconda3/envs/interpbench`), which has
`third_party/InterpBench/circuits-benchmark` installed in editable mode. Run from the repo root:

```bash
conda activate interpbench
export WANDB_MODE=disabled
python benchmarks/interpbench/run_cf_shapley.py --case 4                 # -> benchmarks/interpbench/results/cf_shapley/
python benchmarks/interpbench/run_acdc.py run acdc -i 4 --interp-bench -d cpu -t 0.01 \
    --seed 1234 --data-size 1000 --abs-value-threshold -o <out dir>
```

Full studies: see `benchmarks/interpbench/experiments/*/` (e.g. `main16/scripts/cf_shapley_all.py`,
`main16/scripts/acdc_sweep.py`, then `main16/scripts/aggregate.py`).

TracrBench (no download needed; models are compiled from `benchmarks/tracrbench/programs/` in seconds):

```bash
python benchmarks/tracrbench/run_cf_shapley.py --case make_sorting     # or --case all -> benchmarks/tracrbench/results/cf_shapley/
python benchmarks/tracrbench/run_acdc.py --case make_sorting           # 16-threshold grid -> benchmarks/tracrbench/results/acdc/
python -m pytest benchmarks/tracrbench/tests -q                        # paper-example unit tests (~1.5 min)
```

## Adding things

- **A new method:** add `methods/<name>/` with a function that takes a model and (clean, corrupted) inputs and
  returns per-node scores or a node set. Then add `benchmarks/<bench>/run_<name>.py` that wires it to the
  benchmark adapter and scores it with `evaluation/metrics.py`.
- **A new benchmark/dataset:** add `benchmarks/<name>/` with an adapter like `interpbench.py` or `tracrbench.py` (load
  model, ground-truth node set in the same `L{layer}H{head}` / `MLP{layer}` labels from `evaluation/components.py`,
  clean/corrupted inputs) and `run_<method>.py` scripts. Don't name it `datasets/`: that would shadow the HuggingFace `datasets` package.
