# ACDC on InterpBench: cases 3 and 13 (reduced scope)

> **Note (2026-11-19 restructure):** paths below were updated to the new layout. `causal_shapley/node_shapley.py` is now `methods/cf_shapley/cf_shapley.py` (method) + `benchmarks/interpbench/run_cf_shapley.py` (runner); `acdc_run/` is now `benchmarks/interpbench/experiments/pilot_cases_3_13/acdc/`, `causal_shapley/results/` is `benchmarks/interpbench/experiments/pilot_cases_3_13/cf_shapley/`, `eval_main16/` is `benchmarks/interpbench/experiments/main16/`.

**Scope.** Per the user's scope change, this run covers only case 3 (regression) and case 13 (classification), InterpBench SIIT weights. The 16-model sweep, IOI, the remaining HF models, the AUROC boxplot and aggregate statistics were cancelled and not run. All results below are from `results/` and `results.csv`.

## 1. Setup
- Conda env `interpbench` (new): `conda create -y -n interpbench -c conda-forge --override-channels python=3.10 graphviz pkg-config` (Python 3.10.22, graphviz 14.1.2 from conda-forge).
- Dependencies from `poetry.lock`, in that env: `POETRY_VIRTUALENVS_CREATE=false poetry install --no-interaction` with `CFLAGS=-I$CONDA_PREFIX/include -I$CONDA_PREFIX/include/graphviz` and `LDFLAGS=-L$CONDA_PREFIX/lib` so pygraphviz builds.
- Checked installed versions against the lockfile: **no mismatches** (190 locked; only platform-specific CUDA/Windows packages absent, e.g. `nvidia-*`, `pywin32`). Git deps at locked commits: acdc 78560d7, auto-circuit 0b74956, iit ed44cbf, tracr 98f4910. `env/pip_freeze.txt` has the full list. No deviation from the lockfile.
- torch 2.3.1, CPU. MPS reports available but was not used (`-d cpu`); `wandb` disabled via `WANDB_MODE=disabled`, `--using_wandb` not passed.
- The Poetry lock format is v2.0, so Poetry 2.3.2 re-resolves it; the result matched the locked versions.

## 2. Implementation choice
`run acdc` (AutoCircuit-based, `commands/algorithms/acdc.py`), not `legacy_acdc`.

Reason: the paper does not name the implementation. The authors' branch `origin/cybershiptrooper/new_experiments` (present in the clone) has the Fig 9 notebook `notebooks/circuit_discovery_comparison.ipynb`, which loads ACDC results from `results/acdc` and lists `"legacy"` as a separate algorithm; the sweep template in `experiments/commands/templates.py` is `python main.py run acdc -i {case} {model_type} -t {threshold} --abs-value-threshold`. This is inferred from the code, not stated in the paper. `legacy_acdc` was not run. `EXPERIMENTS.md`'s `eval iit_acdc` no longer exists at HEAD (removed by commit ed5fa07).

`--abs-value-threshold` was passed to match the template; at HEAD it does not reach the decision (`acdc.py:174` calls `build_circuit` without it, and `auto_circuit/prune_algos/ACDC.py:166` compares `faith - prev_faith < tao`), so it has no effect.

Metrics: `mse` (regression), `kl_div` (classification), via `acdc.py:85`, matching App. D.

## 3. Parameters
- **Threshold grid (16 points, authors'):** `[0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.025, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 10.0, 20.0, 50.0, 100.0]`. Source: `origin/cybershiptrooper/new_experiments:experiments/commands/circuit_discovery_config.py` (the paper does not give a grid).
- **Data:** `--data-size 1000` (default). Case 3 has only 256 unique inputs (4 tokens^4 positions), so it uses all 256 clean / 256 corrupted; case 13 uses 1000 each. Data seeds are the defaults (clean 42, corrupted 43).
- **Seed:** 1234 (CLI default). One seed per point; no variance estimate.
- **Code version:** repo HEAD 220791e (2024-10-29), later than the paper-era branch. `prepare_circuit.py` and `_acdc_utils.py` were rewritten between them (`git diff -w` shows substantial changes); I read the HEAD code but did not audit equivalence with the paper-era code.

## 4. Exact commands
```bash
# one point (scripts/sweep.py runs this for every case/threshold)
python benchmarks/interpbench/run_acdc.py run acdc -i <case> --interp-bench -d cpu -t <th> \
  --torch-num-threads 4 --seed 1234 --data-size 1000 --abs-value-threshold -o results/case_<case>/t_<th>
# full sweep (resumable)
nohup python scripts/sweep.py > logs/sweep.log 2>&1 &
python scripts/aggregate.py   # results.csv, auroc.csv, roc_cases_3_13.png
python scripts/diag_case13.py # single-edge diagnostic, see section 6
```
3 workers x 4 threads. `benchmarks/interpbench/run_acdc.py` (originally `scripts/run_main.py`) replaces `get_default_output_dir()` at runtime (no repo edit); the HF cache is now shared at `benchmarks/interpbench/hf_cache/` and outputs go to the `-o` dir. Sweep runtime about 2 minutes (each point about 5-13 s).

## 5. Results
32 of 32 points completed (`status=ok`; each has `result.pkl`; no tracebacks in any `logs/run_case*`). `scripts/aggregate.py` also asserts that the prepared raw `final_circuit.pkl` equals the TP+FP set in `result.pkl`, for every point.

Smoke checks: t=0.0 gives TPR=FPR=1.0 (full graph), t=100 gives empty (TPR=FPR=0), both cases.

**ROC endpoints (identical for both cases):** points from all 16 thresholds, sorted by (FPR, TPR); the authors' `make_monotonically_increasing` applied (no points removed in either case); `(0,0)` and `(1,1)` added; `pessimistic_auc`. Code copied verbatim from the authors' branch (`interp_utils/circuit_discovery/pessimistic_roc.py`) into `scripts/aggregate.py`. Trapezoid AUC on the same points is reported for reference.

| Case | Type | Edge AUROC (pessimistic, as authors') | Edge AUROC (trapezoid) | Node AUROC (pessimistic) | Node AUROC (trapezoid) |
|---|---|---|---|---|---|
| 3 | regression | **0.985** | 0.992 | 1.000 | 1.000 |
| 13 | classification | **0.600** | 0.743 | 0.844 | 0.891 |

`results.csv` has one row per case/threshold with node/edge TPR/FPR, raw ACDC edge count, prepared (`eval_*`) counts, ground-truth and full-graph sizes, runtime and status. `roc_cases_3_13.png` is the ROC plot; `auroc.csv` has both AUC variants.

Representative points (edge TPR / edge FPR):
- Case 3: t=0.0 1.00/1.00; t=1e-5 1.00/0.265; t=1e-4 1.00/0.061; t=1e-3 to 0.1 0.75/0.00; t=0.2 0.25/0.00; t>=0.5 empty.
- Case 13: t=0.0 1.00/1.00; t=1e-5 0.667/0.14; t=1e-4 to 1.0 0.667/0.10; t=10 0.00/0.10; t=20 0.00/0.06; t>=50 empty.

## 6. Why case 13 is low (verified, with the cause of the mismatch being inference)
TPR stays at 2/3 from t=1e-5 to t=1.0 (the prepared edge set is stable from t=1e-4 to t=1.0, 7 edges). The ground-truth edge `blocks.0.hook_mlp_out -> blocks.1.hook_resid_post` is never found (FN at every threshold except t=0.0). The FP set includes `mlp0 -> mlp1` and `mlp1 -> resid_post`.

`scripts/diag_case13.py` (`logs/diag_case13.log`), single-edge resample patches on the 1000-sample dataset, KL on output positions:

| Edge patched | KL vs clean | Argmax agreement with clean |
|---|---|---|
| GT `mlp0 -> resid_post` | 0.00000 | 1.0000 |
| non-GT `mlp0 -> mlp1` | 45.46 | 0.395 |
| non-GT `mlp1 -> resid_post` | 48.09 | 0.395 |

Tracr model is 1 layer (`HL n_layers: 1`); LL is 2 layers. The GT edge exists because `_acdc_utils.py:96-97` redirects edges into Tracr's output to the LL output. In this trained model the direct edge has no effect and the signal goes through MLP1. ACDC is right about the model and the GT label is what it misses, so AUROC 0.60 here says more about the GT mapping for this case than about ACDC. Whether SIIT training was meant to produce that path was not investigated. The direct edge's `||unembed(d0)||` is 4.9 (not 0), yet KL is about 0; I did not work out why (e.g. uniform logit shift).

ACDC does find `resid_pre -> head0` and `head0 -> mlp0` on case 13 through the whole range up to t=1.0.

Case 3: the missed edge in the 1e-3 to 0.1 range is `resid_pre -> head2`, the positional input to the fraction head; it appears at t<=1e-4, with extra FPs.

## 7. Comparison with Fig 9b (only)
Fig 9b plots other methods' edge AUROC **minus** ACDC's, so it does not give ACDC's value. Reading bars by eye at higher zoom (values approximate):

| Case | Node SP - ACDC | Edge SP - ACDC | EAP - ACDC | EAP-IG - ACDC |
|---|---|---|---|---|
| 3 | -0.05 | +0.02 | +0.01 | +0.01 |
| 13 | -0.13 | ~0.00 | -0.04 | +0.005 |

Since every AUROC is in [0,1], `other = ACDC + d` implies `ACDC <= 1 - d` for positive d and `ACDC >= -d` for negative d. So Fig 9b implies:
- Case 3: ACDC is about at most 0.98 and at least about 0.05. Our 0.985 is at that upper bound, within by-eye reading error.
- Case 13: ACDC at most about 0.995 and at least about 0.13. Our 0.600 is inside this range.

**Conclusion: Fig 9b cannot confirm or refute a match.** It only bounds ACDC loosely. I do not claim a replication. The paper's per-case absolute ACDC bars (Fig 18) were not used, per the scope; they are the right place to look next.

## 8. Failed, skipped, deviations
- **Failed:** none of the 32 points. **Cancelled by the user:** sweep over the other 14 models, IOI, the remaining HF models.
- `legacy_acdc` not run; no alternative-seed or data-size runs.
- Deviations from the paper: code at HEAD (later than the paper-era code, see section 3); grid taken from the authors' branch since the paper omits it; case 3's data is 256 unique inputs.
- **Repo changes:** none by this run (`repo_changes.patch` is empty). `git status` in `InterpBench/` shows `M DEMO_InterpBench.ipynb` and `?? circuits-benchmark/`. Both appeared at 10:53 from an ipykernel (PID 15301, started 10:53, not started by this run) executing the demo notebook, whose first cell clones `circuits-benchmark`. My sweep had finished by 10:53:04 and neither path affects it. I left them untouched.
- Stray command artefact: `/tmp/none/nothing-0.0.3-py2.py3-none-any.whl` (a mistaken `pip download nothing`; not installed). Left in place because of the rule against deleting outside `acdc_run/`.
- A mistaken `rm -f /dev/null` was also issued once; the OS refused it ("Operation not permitted") and nothing changed.
