# TracrBench in causal_mech_interp: code explained with quotes from the papers

This benchmark contains the **57 TracrBench transformers that GPT-4-turbo implemented correctly**. Each one is a
RASP program compiled by Tracr into a transformer whose circuit is known exactly. This document walks through each
part of the code and quotes the passage from the papers that motivates it. Section 7 lists every unit test, with the
example it checks and the quote it comes from.

- **TracrBench**: H. Thurnherr, J. Scheurer. *TracrBench: Generating Interpretability Testbeds with Large Language
  Models.* arXiv:2409.13714 (ICML 2024 MI workshop). Release: `github.com/HannesThurnherr/TracrBench`, pinned at
  commit `48abdd9749b568af1015bcee72ff19140063cc5e`.
- **Tracr**: D. Lindner, J. Kramár, S. Farquhar, M. Rahtz, T. McGrath, V. Mikulik. *Tracr: Compiled Transformers as a
  Laboratory for Interpretability.* arXiv:2301.05062 (NeurIPS 2023).

| File | Section |
|---|---|
| `fetch_programs.py` | 1. Which 57 programs, and where they come from |
| `programs/*.py`, `programs/index.json` | 1. The programs, verbatim |
| `tracrbench.py` (`compile_program`, `build_case`) | 2. Compilation, 3. Conversion to TransformerLens |
| `tracrbench.py` (`compiled_components`, `ground_truth`) | 4. Ground truth from the compiler |
| `verify_released.py` | 5. Checking against the released transformers |
| `tracrbench.py` (`get_inputs`, `constant_components`), `run_cf_shapley.py`, `run_acdc.py` | 6. Inputs and evaluation |
| `tests/` | 7. Unit tests from the papers |

---

## 0. What the benchmark is for

TracrBench motivates the dataset like this:

> "the lack of ground truth mappings between model weights and their functional roles hinders the effective
> evaluation of interpretability methods, impeding overall progress. Tracr, a method for generating compiled
> transformers with inherent ground truth mappings in RASP, has been proposed to address this issue."
> (TracrBench, Abstract)

> "This allows researchers to validate the outputs of their novel interpretability methods against the ground
> truth. Our dataset of compiled models thus serves as an interpretability testbed." (TracrBench, Sec. 2)

Tracr describes the same use:

> "the known structure of Tracr-compiled models can serve as ground-truth for evaluating interpretability methods."
> (Tracr, Abstract)

Both papers also say what the benchmark does **not** show. We repeat this in Section 6.

> "Its intended use is the testing of interpretability methods. It is unsuitable as a target for interpretability
> method development due to its small size and the fact that Tracr weights are very dissimilar to those of trained
> transformers in terms of sparsity and matrix-rank." (TracrBench, Sec. 6)

> "we should interpret experiments conducted on compiled models carefully, and treat evaluations based on them as a
> minimum bar rather than a full validation of a technique." (Tracr, Sec. 7)

---

## 1. Which 57 programs (`fetch_programs.py`, `programs/`)

### The paper

> "[we] introduce TracrBench, a novel dataset consisting of 121 manually written and LLM-generated, human-validated
> RASP programs and their corresponding transformer weights. … GPT-4-turbo, with a 20-shot prompt and best-of-5
> sampling, correctly implements only 57 out of 101 test programs, necessitating the manual implementation of the
> remaining programs." (TracrBench, Abstract)

> "Finally, we take 20 samples to use as examples in the prompt and use the remaining 101 samples as our test set."
> (TracrBench, Sec. 3)

> "Overall, gpt-4-turbo achieves the highest pass rate of 56% … with gpt-4-turbo achieving a score of 0.29 (out of
> 1.0)" (TracrBench, Sec. 4.1)

### The code

The 57 programs are the ones GPT-4-turbo got right in the paper's main experiment. The paper doesn't list them; the
release records them in `results/full_prompt/evaluation_results_gpt-4-turbo-2024-04-09_20240510.json`. Its
`successes` dict has an entry for each of the 101 test programs, and the entry is a non-empty list when the program
was solved. `fetch_programs.gpt4_successes()` selects those. Two checks show this is the paper's experiment:

| | paper | this file |
|---|---|---|
| programs solved | "57 out of 101" | 57 / 101 |
| pass rate | "56%" | 0.564 |
| difficulty-weighted score | "0.29" | 0.293 |

The difficulty-weighted score follows the paper's definition: "weights each success by the number of RASP functions
in the program" (Sec. 4). The release's `visualize_results()` computes it as
`sum(n_rasp[k] for solved k) / sum(n_rasp[k] for all k)`.

**Which code is compiled.** For each of the 57 tasks we compile the **release's reference RASP program**
(`eval_data.json` → `rasp_code`). We do not compile GPT-4-turbo's generated code. The reference programs are the ones
"human-validated" and shipped as "their corresponding transformer weights", and Section 5 shows that our compiled
weights match the released ones. GPT-4-turbo's success only selects *which* tasks are included.

`fetch_programs.py` downloads `eval_data.json` and the GPT-4-turbo results at the pinned commit into
`upstream_cache/`. It then writes:

- `programs/<name>.py`: the reference `rasp_code`, verbatim, between `# ---- begin/end verbatim` markers. The header
  adds `import math` because some upstream programs (`make_hyperbolic_cosine`, `make_hyperbolic_tangent`) call
  `math.*` without importing it. Every program was read before it was first executed. They use only `rasp`, `math`
  and plain Python.
- `programs/index.json`: all 101 test programs, each with `instruction`, `number_of_rasp_functions`,
  `number_of_lines` and `gpt4_turbo_success`. For the 57 it also stores the verbatim `ground_truth_function`, which
  is kept out of the program modules because some of them redefine the same helper names (e.g. `pow_of_n`)
  differently.

The 101 names in the release equal Appendix A's "Complete list of Algorithms", in the same order
(`test_test_set_is_appendix_a`).

---

## 2. Compilation (`compile_program`, `build_case`)

### The paper

The fourth of the paper's five verification steps compiles each program, and its footnote fixes the context size:

> "4. Transformer weights compilation: Run the actual RASP-to-transformer compilation process to expose runtime
> errors like a division by zero." (TracrBench, Sec. 2)

> "The inputs are lists of random length between 1 and the maximum length selected for our compilation (which is
> 10)." (TracrBench, Sec. 2, footnote 1)

The remaining settings are in the release's `check_compileability`:
`compile_rasp_to_model(op, vocab={0..9}, max_seq_len=10, compiler_bos="BOS", mlp_exactness=1000)`.

Tracr describes the compilation itself:

> "Tracr translates RASP programs to transformer weights in six steps: 1. Construct a computational graph … 2. Infer
> s-op input and output values … 3. Independently translate s-ops into model blocks … 4. Assign components to layers
> … 5. Construct the model … 6. Assemble weight matrices." (Tracr, Sec. 3)

### The code

`VOCAB = {0..9}`, `MAX_SEQ_LEN = 10`, `COMPILER_BOS = "BOS"` and `MLP_EXACTNESS = 1000` are the release's settings.
`compile_program()` calls `tracr.compiler.compiling.compile_rasp_to_model` with them. The installed tracr is the fork
InterpBench uses (`FlyingPumba/tracr@98f4910`). It returns `TracrOutput(model, graph, craft_model)` rather than only
the model, and we need the graph and the craft model for the ground truth (Section 4). Section 5 shows that this fork
reproduces the released weights exactly.

`load_case(name)` compiles the program (cached per process) and returns a `TracrBenchCase` with `model`, `gt`,
`gt_ops`, `gt_edges`, `is_categorical()` and `get_max_seq_len()`. These mirror the interface that
`benchmarks/interpbench/interpbench.py` and upstream ACDC expect. Compiling all 57 takes about 15 s on a laptop CPU.

---

## 3. Conversion to TransformerLens (`build_case`)

### The paper

> "To facilitate the use of our dataset, we provide both the RASP programs and their corresponding compiled
> transformers as PyTorch … models in Transformerlens" (TracrBench, Sec. 3)

> "Models compiled by Tracr can be translated into weights of any standard decoder-only transformer model (without
> layer norm)." (Tracr, Sec. 3)

### The code

We use InterpBench's `HookedTracrTransformer.from_tracr_model`. It copies every attention and MLP weight one to one,
and it builds the unembedding by **projecting the residual stream onto the output s-op's subspace**. It also enables
`use_attn_result` and `use_split_qkv_input`, which per-head patching in `methods/cf_shapley` and ACDC need.

**Why not the release's converter.** The release's `transformerlens_models.tracr_to_tl` sets
`W_U = np.eye(d_model, d_vocab_out)`. That reads the *first* `d_vocab_out` residual dimensions as the output. This
is only right when the output s-op's dimensions happen to come first in tracr's sorted residual layout. With the
released `W_U`, only 9 of the 57 released models decode correctly on the paper's own test pairs (Section 5). With
the projected `W_U`, the released weights decode correctly wherever the weights themselves are right.

`test_transformerlens_model_matches_tracr_model` checks, for all 57 programs, that the TransformerLens model decodes
exactly like tracr's own JAX model (`AssembledTransformerModel.apply`).

---

## 4. Ground truth from the compiler (`compiled_components`, `ground_truth`)

### The paper

Tracr places each RASP operation in a known component:

> "Elementwise operations become MLP blocks, and select-aggregate operations become attention blocks." (Tracr,
> Sec. 3, step 3)

> "Tracr translates selector width directly into an efficient implementation in Craft consisting of an attention
> layer and an MLP layer." (Tracr, App. D.2)

> "To construct a transformer model, we need to allocate all model blocks in the computational graph to layers. …
> the transformer architecture has alternating attention and MLP layers, and all computations that depend on each
> other need to be in the correct order." (Tracr, Sec. 3, step 4)

> "First, we combine parallel MLP layers into a single layer and parallel attention heads into a single layer."
> (Tracr, Sec. 3, step 6)

> "the assembled model which has two no-op components because models blocks always need to have one attention and
> one MLP layer." (Tracr, Fig. 4(c))

Components communicate through dedicated residual-stream variables:

> "we embed each s-op in its own orthogonal subspace, which is reserved for its sole use throughout the entire
> network." (Tracr, Sec. 3, step 5)

> "WQK acts as a bilinear operator reading from the residual stream, and WOV is a linear operator both reading from
> and writing to the residual stream." (Tracr, Sec. 2.1)

### The code

**Nodes.** `compiled_components(craft_model)` lists every attention head and MLP the compiler built, at the exact
(layer, head) where tracr's assembler puts it. It calls tracr's own placement function,
`assemble._get_model_config_and_module_names`, so it doesn't re-derive the placement with a heuristic.
`ground_truth().nodes` is that set, in the repo-wide labels `L{layer}H{head}` / `MLP{layer}`
(`evaluation/components.py`). Every other component of the architecture is a padding no-op (`no_ops`). For all 57
programs, the ground-truth components are exactly the components with nonzero weights
(`test_ground_truth_is_exactly_the_nonzero_components`).

**Operations.** `gt_ops[component]` lists the RASP operations a component implements, as `(label, type)`. A block
implements a RASP node if it writes that node's variable. For `SelectorWidth`, the head writes the helper variable
`<label>_selector_width_attn_output` and the MLP writes `<label>`. The two compiler optimisations the paper describes
are visible here. Consecutive `Map`s become one `Map` (`make_binarize`: two `Map`s in the source, one `Map` in
`MLP0`). Parallel MLPs are merged (`make_sum_digits`: `MLP0` holds `tens_place` and `ones_place`).

**Edges.** `gt_edges` contains `(src, dst)` whenever `dst` reads a residual variable that `src` writes. A head reads
its Q, K and V input spaces; an MLP reads its first layer's input space. The token embedding (`embed`) writes
`tokens`, the position embedding (`pos_embed`) writes `indices`, and `output` reads the program's output variable.
Two auxiliary directions are left out. Every block may read them, and neither is dataflow: `one` (a constant used as
a bias) and `tokens:BOS`. On BOS, Tracr App. B says: "we use the BOS token as a 'default' position to attend to: it
is attended to iff no other token is". `test_gt_edges_form_a_circuit` checks that every ground-truth component lies
on a path from an embedding to `output`.

**What the 57 circuits look like.** The models are small. 45 have a single layer, the largest has 4 layers, and every
model has one head per layer. **40 of the 57 programs compile to a single MLP.** The paper explains why GPT-4-turbo's
successes skew this way: "the successes are strongly concentrated among the easy, low-difficulty programs"
(Sec. 4.1). The full table:

| case | #RASP fns | layers x heads | ground truth: component: RASP op | no-op components | GT constant on inputs |
|---|---|---|---|---|---|
| `make_absolute` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_alternate_elements` | 4 | 1x1 | MLP0: SequenceMap | L0H0 | - |
| `make_apply_threshold` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_arctangent` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_binarize` | 4 | 1x1 | MLP0: Map | L0H0 | - |
| `make_check_divisibility` | 2 | 1x1 | MLP0: Map | L0H0 | - |
| `make_check_fibonacci` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_check_multiple_of_first` | 9 | 2x1 | MLP0: Map; L1H0: Aggregate; MLP1: SequenceMap | L0H0 | MLP0 |
| `make_check_multiple_of_n` | 9 | 3x1 | MLP0: Map; L1H0: SelectorWidth; MLP1: SelectorWidth; MLP2: Map | L0H0, L2H0 | - |
| `make_check_power_of_n` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_check_prime` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_check_square` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_clip` | 12 | 3x1 | MLP0: Map; MLP1: SequenceMap; MLP2: SequenceMap | L0H0, L1H0, L2H0 | MLP0 |
| `make_cosine` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_count_frequency` | 6 | 1x1 | L0H0: SelectorWidth; MLP0: SelectorWidth | - | - |
| `make_count_greater_than` | 6 | 1x1 | L0H0: SelectorWidth; MLP0: SelectorWidth | - | - |
| `make_count_less_than` | 6 | 1x1 | L0H0: SelectorWidth; MLP0: SelectorWidth | - | - |
| `make_count_occurrences` | 6 | 1x1 | L0H0: SelectorWidth; MLP0: SelectorWidth | - | - |
| `make_count_prime_factors` | 2 | 1x1 | MLP0: Map | L0H0 | - |
| `make_cube_each_element` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_cube_root` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_decrement` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_decrement_to_multiple_of_three` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_divide_by_length` | 8 | 2x1 | L0H0: SelectorWidth; MLP0: SelectorWidth; MLP1: SequenceMap | L1H0 | L0H0, MLP0 |
| `make_element_double` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_element_subtract_constant` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_exponential` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_factorial` | 4 | 1x1 | MLP0: Map | L0H0 | - |
| `make_first_element` | 8 | 2x1 | MLP0: Map; L1H0: Aggregate | L0H0, MLP1 | MLP0 |
| `make_histogram` | 6 | 1x1 | L0H0: SelectorWidth; MLP0: SelectorWidth | - | - |
| `make_hyperbolic_cosine` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_hyperbolic_sine` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_hyperbolic_tangent` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_identity` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_increment` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_increment_by_index` | 4 | 1x1 | MLP0: SequenceMap | L0H0 | - |
| `make_increment_to_multiple_of_three` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_mask_sequence` | 4 | 1x1 | MLP0: SequenceMap | L0H0 | - |
| `make_multiply_by_length` | 8 | 2x1 | L0H0: SelectorWidth; MLP0: SelectorWidth; MLP1: SequenceMap | L1H0 | L0H0, MLP0 |
| `make_negation` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_next_prime` | 2 | 1x1 | MLP0: Map | L0H0 | - |
| `make_nth_fibonacci` | 4 | 1x1 | MLP0: Map | L0H0 | - |
| `make_rank` | 7 | 2x1 | L0H0: SelectorWidth; MLP0: SelectorWidth; MLP1: Map | L1H0 | - |
| `make_reflect` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_remove_duplicates` | 12 | 4x1 | L0H0: SelectorWidth; MLP0: Map+SelectorWidth; MLP1: SequenceMap; MLP2: Map; MLP3: SequenceMap | L1H0, L2H0, L3H0 | - |
| `make_replace_small_tokens` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_round` | 4 | 1x1 | MLP0: Map | L0H0 | - |
| `make_sign` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_sine` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_sorting` | 12 | 3x1 | MLP0: SequenceMap; L1H0: SelectorWidth; MLP1: SelectorWidth; L2H0: Aggregate | L0H0, MLP2 | - |
| `make_square_each_element` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_square_root` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_sum_digits` | 6 | 2x1 | MLP0: Map; MLP1: SequenceMap | L0H0, L1H0 | - |
| `make_tangent` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_triple` | 3 | 1x1 | MLP0: Map | L0H0 | - |
| `make_zero_even_indices` | 6 | 2x1 | MLP0: Map; MLP1: SequenceMap | L0H0, L1H0 | MLP0 |
| `make_zero_every_third` | 7 | 2x1 | MLP0: Map; MLP1: SequenceMap | L0H0, L1H0 | MLP0 |

("GT constant on inputs" is explained in Section 6. It is computed on the default 2 × 1,000 inputs.)

`make_sorting` is the paper's own sort example. Tracr's Fig. 9 says of sort with duplicates: "Attn 1 is a no-op,
MLP 1 adds a small multiple of indices to the keys, and the rest of the model essentially implements sort_unique",
and the compiled benchmark model has exactly this layout (`test_fig9_sort_with_duplicates_layout`).

---

## 5. Checking against the released transformers (`verify_released.py`)

### The paper

> "5. Compiled transformer correctness: Empirically test whether the resulting transformer actually performs the
> same computation as the RASP code using the same 1,000 test input-output pairs from step 2." (TracrBench, Sec. 2)

> "We then manually write the remaining RASP programs, ensuring that all programs in the dataset are correct and of
> high quality." (TracrBench, Sec. 3)

### The code

`verify_released.py` downloads `dataset/<name>/tl_model.pt` for the 57 programs at the pinned commit. These files
are whole pickled `HookedTransformer` objects, so a normal `torch.load` would run any code the pickle names. The
script instead reads them with `SafeUnpickler`, which turns every global into an inert stub and only rebuilds
tensors. It then compares their weights with ours and runs both on the paper's own 1,000 test pairs per program
(`eval_data.json` → `test_lists`). Results at the pinned commit:

| | count |
|---|---|
| released weights **bit-identical** to our compilation (all weights except `W_U`) | **54 / 57** |
| our models that pass all 1,000 test pairs | **56 / 57** |
| released weights that pass, with our projected `W_U` | 53 / 56 comparable |
| released models that pass with the released `W_U = eye(d_model, d_vocab_out)` | 9 / 57 |

We traced each discrepancy to its cause:

| program | released weights | our model (reference program) |
|---|---|---|
| `make_check_prime` | compiled from the `primecheck` **printed in the paper's Appendix B**, `for i in range(2, int(n/2))`. That version calls 0, 1, 4 and 5 prime; bit-identical match, 22.5% of test pairs correct | the release's corrected `primecheck` (100%) |
| `make_mask_sequence` | compiled with `index=0`; 2.4% correct | `index=1`, as Appendix A specifies: "(make the default index 1)" (100%) |
| `make_replace_small_tokens` | compiled with `threshold=3`, so its residual stream is one dimension narrower | `threshold=2`, as Appendix A specifies: "(make the default threshold 2)" (100%) |
| `make_check_power_of_n` | same as ours (56.1%) | same (56.1%). See below |

`make_check_power_of_n` is an upstream bug that both models share. The task says "1 and n itself, also count as
power of n since they correspond to n^0 and n^1". The reference RASP's `pow_of_n(2, 1)` returns 0, but the
release's ground-truth function returns 1, so every test input containing a 1 fails. The circuit is unaffected:
one `Map` in `MLP0`, whatever the lookup table says. We keep the reference program, and
`test_five_stage_pipeline[make_check_power_of_n]` asserts this exact, known mismatch.

---

## 6. Inputs and evaluation (`get_inputs`, `constant_components`, `run_cf_shapley.py`, `run_acdc.py`)

### Inputs

TracrBench tests programs on "lists of random length between 1 and the maximum length selected for our compilation
(which is 10)" (Sec. 2, fn. 1). For circuit discovery, `get_inputs()` follows InterpBench's default instead
(`TracrBenchmarkCase.get_clean_data(variable_length_seqs=False)`): **full-length sequences**, i.e. BOS plus 10 tokens
drawn uniformly from `{0..9}`. Clean and corrupted inputs are drawn independently (seeds `s` and `s + 1`), and the
i-th clean input is paired with the i-th corrupted one (`pairing="index"`; `"all"` takes every combination). We do
not use variable lengths, because a clean/corrupted pair would then have different padding masks, and patching
between them is not well defined. It would also break `methods/cf_shapley`'s check that patching every component
from x′ reproduces f(x′). (The unit tests in Section 7 do use the paper's random-length inputs. `run_on_sequences`
batches them by length, so no padding is involved.)

### What resample ablation cannot see: `constant_components`

Some ground-truth components produce the same output on every input in this distribution. Patching such a component
from x′ into x changes nothing, so **no ablation-based method (CF Shapley, ACDC, …) can find it**. Two kinds occur:

- **Functions of position only.** With fixed-length inputs, `indices` are the same for every input. For example,
  `make_first_element`'s `MLP0` computes `Map(lambda x: 0, indices)`, and `make_zero_even_indices`'s `MLP0` computes
  index parity. `make_clip`'s `MLP0` computes constants (`Map(lambda x: 2, tokens)`).
- **Functions of length.** In `make_divide_by_length` and `make_multiply_by_length`, `L0H0` and `MLP0` compute the
  length, which is always 10.

With the default 2 × 1,000 inputs, 7 of the 57 programs have such components; see the table in Section 4. The count
depends on the sample. For example, `make_check_multiple_of_n`'s final `Map` only changes when all 10 tokens are
even (probability 1/1024), so on small samples it is constant too. Both runners therefore compute the constant
components on the inputs they actually use, and report two scores: one against the full ground truth, and one
against the **observable ground truth** (the GT minus components that are constant on those inputs).

### Caveats when reading scores

- **The only non-circuit components are no-ops.** The compiler builds only what the program needs, so every
  component outside the ground truth has all-zero weights (Section 4). A method that drops exactly the zero
  components gets a perfect node score. Node-level results on TracrBench are therefore a sanity check, the "minimum
  bar" in Tracr's words. They do not measure whether a method can separate a circuit from active distractors.
  `gt_ops` and `gt_edges` support finer evaluations.
- **The four `make_count_*` programs and `make_histogram` have no no-ops.** All their components are in the ground
  truth, so node AUROC is undefined there, and the runners report `null`.
- **All 57 programs have categorical outputs.** So both methods use their classification metric: KL divergence for
  CF Shapley, `kl_div` for ACDC.

### Runners

`run_cf_shapley.py` and `run_acdc.py` have the same interface and output format as their
`benchmarks/interpbench/` counterparts. The methods themselves are not modified.

- `run_cf_shapley.py --case <name|all>` runs exact node-level CF Shapley (`methods/cf_shapley`). A TracrBench model
  has at most 8 players, so all 2^n coalitions are cheap. It writes `results/cf_shapley/<case>.json`, with the same
  fields as InterpBench plus `gt_constant_components`, `gt_ops`, `gt_edges`, `no_op_components`,
  `confusion_observable_gt` and `node_auroc_observable_gt`.
- `run_acdc.py --case <name|all>` calls the InterpBench authors' AutoCircuit ACDC (`ACDCRunner.run`) directly on the
  compiled model (see `methods/acdc/README.md`). It runs InterpBench's 16-point threshold grid and writes
  `results/acdc/<case>.json`: predicted nodes and confusion matrices per threshold, plus a pessimistic node AUC
  (`evaluation/metrics.py`).

---

## 7. Unit tests from the papers (`tests/`)

Run all tests (about 1.5 minutes on a laptop CPU):

```bash
conda activate interpbench
python -m pytest benchmarks/tracrbench/tests -q
```

### From the TracrBench paper (`tests/test_tracrbench_paper.py`)

| test | example / claim checked | quote |
|---|---|---|
| `test_57_of_101_test_programs` | the release's GPT-4-turbo results solve 57 of the 101 test programs, and those are `CASES` | "GPT-4-turbo, with a 20-shot prompt and best-of-5 sampling, correctly implements only 57 out of 101 test programs" (Abstract) |
| `test_pass_rate_and_difficulty_weighted_score` | 57/101 rounds to 56%; difficulty-weighted score rounds to 0.29 | "gpt-4-turbo achieves the highest pass rate of 56%" … "gpt-4-turbo achieving a score of 0.29 (out of 1.0)" (Sec. 4.1); the score "weights each success by the number of RASP functions in the program" (Sec. 4) |
| `test_test_set_is_appendix_a` | the 101 release names equal Appendix A's list (transcribed into the test), in order | "use the remaining 101 samples as our test set" (Sec. 3); Appendix A, "Complete list of Algorithms" |
| `test_difficulty_distribution` | max 43 RASP functions; most programs have 3 to 10 | "most programs are quite easy, containing 3 to 10 RASP functions, but there is a long tail of more complex programs with up to 43 RASP function calls" (Sec. 3) |
| `test_five_stage_pipeline[<57 programs>]` | all five stages for each program, on 1,000 random lists of length 1–10: (1) the program runs, (2) it matches the release's Python ground-truth function (`make_check_power_of_n`: only the known mismatch at x = 1), (3) tracr's `dynamic_validate` reports no issues, (4) it compiles, (5) the compiled transformer's outputs equal the RASP outputs | "A program M(P) is considered correct if it passes all five steps" … "2. Output correctness: … using 1,000 input-output pairs generated by a manually written Python function" … "5. Compiled transformer correctness: … using the same 1,000 test input-output pairs from step 2" (Sec. 2); "The inputs are lists of random length between 1 and the maximum length selected for our compilation (which is 10)" (fn. 1) |
| `test_transformerlens_model_matches_tracr_model[<57>]` | our TransformerLens model decodes exactly like tracr's JAX model | "we provide both the RASP programs and their corresponding compiled transformers as PyTorch … models in Transformerlens" (Sec. 3) |
| `test_compiler_settings` | context = 10 + BOS; vocab {0..9} plus BOS and PAD | "the maximum length selected for our compilation (which is 10)" (fn. 1) |
| `test_figure2_index_parity` | **[5, 5, 5, 5] → [0, 1, 0, 1]**, in RASP and in the compiled transformer | Fig. 2: "Make a RASP program that replaces each element with the parity (0 for even, 1 for odd) of its index. Example: [5, 5, 5, 5] --> [0, 1, 0, 1]" |
| `test_appendix_c_select_aggregate_selectorwidth_map_sequencemap` | on **[1, 2, 3, 4]**: GT selector matrix; Aggregate **[3, 3.5, 4, None]**; SelectorWidth **[3, 2, 1, 0]**; Map x\*3+1 **[10, 7, 4, 1]**; SequenceMap x\*y+x **[12, 9, 5, None]** | App. C: "If the rasp.tokens-sequence is [1, 2, 3, 4] the selector will look like this: [False, True, True, True] [False, False, True, True] [False, False, False, True] [False, False, False, False]" … "[3, 3.5, 4, None]" … "[3,2,1,0]" … "[10, 7, 4, 1]" … "so sequenceMap_combination is [12, 9, 5, None]". (The paper's comment list then gives 0 for the last entry, "because 0 \* None + 0 = 0"; RASP returns None.) |
| `test_appendix_c_selectorwidth_compiles` | the compiled SelectorWidth example outputs **[3, 2, 1, 0]** on [1, 2, 3, 4] | as above |
| `test_appendix_c_make_max_example_does_not_run_as_printed` | the printed `make_max` raises `TypeError` (`len()` of a single token) | App. C: "max([1,2,6,-2,1]) # returns [6,6,6,6,6]"; `sequence_length = rasp.Map(lambda x: len(x), rasp.tokens)` |
| `test_appendix_b_sort` | Appendix B's `make_sort` / `make_sort_unique`, verbatim: **[4, 3, 3, 4, 0, 9]** sorted, [3, 1, 2] → [1, 2, 3]; the compiled `make_sorting` gives the same | App. B: "a sorting algorithm in RASP would count, for each entry, the number of other entries smaller than itself and then use these counts to rearrange the original elements" |
| `test_appendix_b_sorting_circuit` | `make_sorting`'s GT ops: SequenceMap (unique keys) → SelectorWidth (count smaller) → Aggregate (rearrange) | same quote |
| `test_appendix_b_primecheck_vs_benchmark_program` | Appendix B's `primecheck`, verbatim, gives [1,1,1,1,1,1,0,1,0,0] on 0..9; the benchmark program and model give the true primes | App. B: `def primecheck(n): for i in range(2,int(n/2)): …` |
| `test_appendix_a_defaults` | **[1, 2, 3] → [0, 2, 0]** (mask, index 1); **[1, 2, 3] → [0, 2, 3]** (threshold 2); **[1, 4, 3, 2] → [0, 1, 1, 0]** (binarize, threshold 3); **[1, 2, 3, 4, 5, 6] → [1, 2, 0, 4, 5, 0]**; **[1, 5, 8] → [2, 5, 7]** (clip [2, 7]); RASP and compiled | App. A: "masks a sequence, replacing every element with 0 except the one at a specified index (make the default index 1)", "replaces tokens smaller than a threshold with zero (make the default threshold 2)", "binarizes elements based on a threshold (make the default threshold 3)", "sets every third element to zero", "clips each element to be within a range (make the default range [2, 7])" (examples from the release's instructions) |
| `test_released_transformers` (skipped unless `verify_released.py` has run) | released weights equal ours for 4 programs; the released `make_check_prime` equals Appendix B's `primecheck` compiled | "we provide both the RASP programs and their corresponding compiled transformers" (Sec. 3) |

### From the Tracr paper (`tests/test_tracr_paper.py`)

| test | example / claim checked | quote |
|---|---|---|
| `test_sec22_sops_and_elementwise` | tokens("hello"), indices("hello"), (3\*indices)("hello") | "tokens("hello") = [h, e, l, l, o], and indices("hello") = [0, 1, 2, 3, 4]" … "(3\*indices)("hello") = [0, 3, 6, 9, 12]" (Sec. 2.2) |
| `test_sec22_select_aggregate` | select(indices, [1, 0, 2], <)("abc") and aggregate with [10, 20, 30] → **[10, 0, 15]** | "p(x, y) = x < y, where x comes from indices, and y comes from the constant s-op [1, 0, 2]" … "aggregate(…, [10, 20, 30]) = [10, 0, 15]" (Sec. 2.2) |
| `test_fig2_residual_stream` | compiled `frac_prevs` (tokens {a, b, c, x}): 14 residual dimensions, 12 of them input embeddings | "The compiled frac_prevs model has a 14-dimensional residual stream, but it uses 12 out of these for the input embeddings. The remaining two dimensions contain the main numerical variables used in the computation: is_x and frac_prevs" (Sec. 4.1) |
| `test_fig2_layers_and_ground_truth` | GT = {MLP0: Map is_x, L1H0: Aggregate frac_prevs}; no-ops L0H0, MLP1; edges embed→MLP0→L1H0→output, pos_embed→L1H0 | "Attn 1 is a no-op, MLP 1 computes the indicator variable is_x, Attn 2 implements the select-aggregate operation to compute frac_prevs, and MLP 2 is a no-op again." (Fig. 2); "the compiled model has four layers, with the first and last layers being no-ops" (Sec. 4.1) |
| `test_fig2_no_ops_have_zero_weights` | no-op components have all-zero weights; the others don't | "two no-op components because models blocks always need to have one attention and one MLP layer" (Fig. 4(c)) |
| `test_appendix_c_frac_prevs_output` | input [bos, x, a, c, x] → **[1, 1/2, 1/3, 1/2]** | "For this example the result will be [1, 1/2, 1/3, 1/2]." (App. C) |
| `test_fig4_value_set_inference` | vocab {x, y}, context 3: tokens {x, y}, indices {0, 1, 2}, is_x {0, 1}; frac_prevs inferred as {0, 1/3, 1/2, 1} (the paper shows {0, 1/3, 2/3, 1/2, 1}); the compiled head still outputs 2/3 on "xxy" | Fig. 4(a) value sets; "This annotation uses simple heuristics that ensure we find a superset of the values an s-op will take" (Sec. 3, step 2). Tracr's heuristic for a numerical mean is {v / n : v ∈ {0, 1}, n ≤ 3}, which misses 2/3. This matters only for MLPs that read `frac_prevs`; none of the 57 programs has a numerical aggregate |
| `test_fig5_sort_unique` | sort_unique on tokens 1..5: GT = {L0H0, MLP0: SelectorWidth; L1H0: Aggregate}, no-op MLP1; a `*_selector_width_attn_output` dimension exists; **[3, 5, 4, 2] → [2, 3, 4, 5]** | "Attn 1 and MLP 1 implement the selector_width primitive … Attn 2 moves the tokens to the desired position, and MLP 2 is a no-op." (Fig. 5) |
| `test_appendix_d2_selector_width_head_computes_one_over_one_plus_w` | on `make_count_less_than`, the head writes **1/(1 + w)** (within 1e-3) and the model outputs w | "the attention head computing x = 1/(1 + w) where w is the desired selector width output. The next MLP layer then computes w = 1/x − 1" (App. D.2) |
| `test_step3_consecutive_elementwise_ops_are_combined` | `make_binarize` (two Maps) → one Map in MLP0; same for `make_zero_every_third` | "we combine consecutive elementwise operations into a single s-op" (Sec. 3, step 3) |
| `test_step6_parallel_mlps_are_combined` | `make_sum_digits`: MLP0 holds both Maps (tens, ones) | "we combine parallel MLP layers into a single layer and parallel attention heads into a single layer" (Sec. 3, step 6) |
| `test_step5_each_sop_has_its_own_subspace[<57>]` | no two components write the same variable, except the selector-width helper | "we embed each s-op in its own orthogonal subspace, which is reserved for its sole use throughout the entire network" (Sec. 3, step 5) |
| `test_ground_truth_is_exactly_the_nonzero_components[<57>]` | GT components have nonzero weights; all others are all-zero | Sec. 3, steps 4–5; Fig. 4(c) |
| `test_fig9_sort_with_duplicates_layout` | `make_sorting`: L0H0 no-op, MLP0 SequenceMap, L1H0/MLP1 SelectorWidth, L2H0 Aggregate, MLP2 no-op; **[4, 3, 3, 4] → [3, 3, 4, 4]** | "Attn 1 is a no-op, MLP 1 adds a small multiple of indices to the keys, and the rest of the model essentially implements sort_unique." (Fig. 9) |
| `test_appendix_b_bos_is_default_attention_target` | `make_first_element`'s head attends to position 1 only, never to BOS | "we use the BOS token as a "default" position to attend to: it is attended to iff no other token is" (App. B) |

### Integration with the repo (`tests/test_adapter.py`)

These are not from the papers. They check that the benchmark fits the existing structure:

- labels are shared with `methods/cf_shapley` and `evaluation/components.py`;
- `get_inputs` has the right shape, BOS in column 0, and is reproducible;
- GT edges form a DAG through which every GT component reaches the output;
- `constant_components` flags the length head;
- CF Shapley gives no-ops and constant components φ = 0 and every other GT component φ > 0;
- upstream ACDC recovers `make_count_less_than`'s GT at τ = 0.01;
- `interpbench.component_of` still works after it moved to `evaluation/components.py`.

---

## 8. Full runs (all 57 cases, default settings)

`run_cf_shapley.py --case all` and `run_acdc.py --case all` (1,000 index-paired inputs), then `summarize.py`
(→ `results/summary.csv`):

| | vs full GT | vs observable GT |
|---|---|---|
| CF Shapley, predicted (\|share\| ≥ 0.03) = GT | 50 / 57 | **57 / 57** |
| CF Shapley, mean node AUROC (52 cases where defined) | 0.972 | **1.000** |
| ACDC τ = 0.01, predicted = GT | 49 / 57 | 56 / 57 |
| ACDC, mean pessimistic node AUC over the 16-point grid (52 cases) | 0.933 | **1.000** |

Every miss against the full GT is a component that is constant on the inputs (Section 6), which no ablation-based
method can see. The one ACDC miss against the observable GT is `make_check_multiple_of_n`. Its output only changes
when all 10 tokens are even (probability 1/1024), so its total effect on random inputs is tiny (v(all) = 4.6e-4).
At τ = 0.01 ACDC prunes everything; at τ ≤ 1e-4 it returns the exact GT. CF Shapley thresholds a share of v(all), so
it isn't affected.

These numbers mostly confirm Section 6's caveat. On TracrBench, both methods separate the active components from
zero-weight no-ops. That is the "minimum bar" the Tracr paper describes, not evidence that either method can tell a
circuit apart from active, irrelevant components.
