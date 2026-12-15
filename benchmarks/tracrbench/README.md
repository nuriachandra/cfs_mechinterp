# TracrBench

The 57 TracrBench programs that GPT-4-turbo implemented correctly (Thurnherr & Scheurer 2024, arXiv:2409.13714),
compiled with Tracr (Lindner et al. 2023). Each program's ground-truth circuit is read from the compiler: which RASP
operation sits in which head or MLP. **TRACRBENCH.md explains every part of the code with quotes from both papers,
and lists the unit tests with the paper examples they check.**

Models are compiled locally from the release's reference RASP programs (`programs/`), so no download is needed. We
do not load the released `tl_model.pt` files. They are pickled objects (loading one can run code), their `W_U` decodes
correctly for only 9 of the 57, and 3 were compiled from different program versions. Our compilation reproduces the
other 54 bit-for-bit (`verify_released.py`, TRACRBENCH.md section 5).

| File | What it does |
|---|---|
| `tracrbench.py` | Adapter: `CASES` (57 names), `load_case` → model + `gt` / `gt_ops` / `gt_edges`, `get_inputs`, `constant_components`, `ACDC_THRESHOLDS` |
| `run_cf_shapley.py` | CF Shapley (`methods/cf_shapley`) on one case or `all` → `results/cf_shapley/<case>.json` |
| `run_acdc.py` | ACDC (upstream AutoCircuit, unmodified) over the 16-point grid → `results/acdc/<case>.json` |
| `programs/` | The 57 reference RASP programs, verbatim, plus `index.json` (all 101 test programs, GPT-4-turbo success, ground-truth functions) |
| `summarize.py` | Both methods' results → `results/summary.csv` + totals (TRACRBENCH.md section 8) |
| `fetch_programs.py` | Regenerates `programs/` from the release at a pinned commit (needs network; already done) |
| `verify_released.py` | Compares our models with the released transformers, reading them safely (needs network) |
| `tests/` | `test_tracrbench_paper.py`, `test_tracr_paper.py` (paper examples), `test_adapter.py` (integration) |
| `TRACRBENCH.md` | Paper quotes for each code section, discrepancies found, unit-test table |

```bash
conda activate interpbench
python benchmarks/tracrbench/run_cf_shapley.py --case all
python benchmarks/tracrbench/run_acdc.py --case all
python benchmarks/tracrbench/summarize.py
python -m pytest benchmarks/tracrbench/tests -q
```

**First full run** (all 57 cases, defaults; logs in `logs/`): CF Shapley predicts exactly the observable GT on
57/57 cases. ACDC at τ = 0.01 matches it on 56/57; the exception is `make_check_multiple_of_n`, whose total effect
falls below τ. Node AUROC / pessimistic AUC against the observable GT is 1.000 for both methods. Every miss against
the full GT is a component that is constant on the inputs.

**Ground truth.** Node labels are `L{layer}H{head}` / `MLP{layer}`, as for InterpBench. `gt` is every component the
compiler built; every other component is an all-zero no-op. `gt_ops` maps each component to the RASP operations it
implements. `gt_edges` lists component-level dataflow, with `embed`, `pos_embed` and `output` as end points.

**Inputs.** Each input is BOS plus 10 tokens drawn uniformly from {0..9}. Clean and corrupted inputs are drawn
independently and paired by index. This is InterpBench's convention, and patching needs it (TRACRBENCH.md
section 6).

**Read scores with these caveats** (TRACRBENCH.md section 6):
- 40 of the 57 programs compile to a single MLP, and the only non-GT components are zero-weight no-ops. So node
  scores are a sanity check, not a test of separating a circuit from active distractors.
- Components that compute only from position or length are constant on fixed-length inputs. No ablation-based
  method can detect them, so the runners also score against the "observable" GT.
- Node AUROC is undefined (`null`) for the 5 programs whose components are all in the GT.
