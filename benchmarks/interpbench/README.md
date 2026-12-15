# InterpBench

Models and ground-truth circuits: HuggingFace `cybershiptrooper/InterpBench` (`ll_model.pth`, `ll_model_cfg.pkl`,
`edges.pkl`), cached in `hf_cache/`. Inputs only: the case classes in `third_party/InterpBench`. We never use the
repo's derived circuits as ground truth.

| File | What it does |
|---|---|
| `interpbench.py` | Adapter: `load_hf_case`, `gt_components` (edges.pkl -> node set), `get_inputs`, `CASES`, `ACDC_THRESHOLDS` |
| `run_cf_shapley.py` | CF Shapley (`methods/cf_shapley`) on one case -> `case{N}.json`, `_v_mean.npy`, `_phi_pairs.npy` |
| `run_acdc.py` | ACDC on one case/threshold via the upstream `main.py` (see `methods/acdc/README.md`) |
| `experiments/pilot_cases_3_13/` | First runs, cases 3 and 13: `acdc/summary.md`, `cf_shapley/node_game_summary.md` |
| `experiments/main16/` | ACDC vs CF Shapley on the 16 main models: `node_comparison.md`, `results.csv` |

## main16 pipeline

```bash
cd benchmarks/interpbench/experiments/main16
python scripts/precheck.py         # input/vocab sanity checks -> results/precheck.*
python scripts/cf_shapley_all.py   # CF Shapley, resumable    -> results/cf_shapley/
python scripts/acdc_sweep.py       # ACDC grid, resumable     -> results/acdc/
python scripts/estimate_cost.py    # which cases are too slow for exact CF Shapley
python scripts/aggregate.py        # -> results.csv, results/acdc_sweep_nodes.csv
python scripts/posthoc.py          # post-hoc diagnostics -> results/posthoc_*.csv
```

Cases 3 and 13 reuse ACDC results from the pilot, and so does CF Shapley case 3.
