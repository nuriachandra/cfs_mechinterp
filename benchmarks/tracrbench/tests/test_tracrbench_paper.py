"""Unit tests from the TracrBench paper (Thurnherr & Scheurer, 2024, arXiv:2409.13714).

Every test quotes the sentence or example it checks; TRACRBENCH.md section 7 lists them with the full quotes.
"""
import os

import numpy as np
import pytest
from tracr.compiler.validating import dynamic_validate
from tracr.rasp import rasp

from benchmarks.tracrbench import tracrbench as tb

# Appendix A, "Complete list of Algorithms": the 101 test programs, transcribed from the paper in its order.
APPENDIX_A = [
    "make_sum_digits", "make_absolute", "make_first_element", "make_nth_fibonacci", "make_count_greater_than",
    "make_double_first_half", "make_decrement", "make_count_frequency", "make_increment_by_index",
    "make_decrement_to_multiple_of_three", "make_hyperbolic_cosine", "make_check_fibonacci", "make_square_root",
    "make_increment_odd_indices", "make_hyperbolic_tangent", "make_hyperbolic_sine", "make_zero_every_third",
    "make_element_second", "make_mirror_first_half", "make_sorting", "make_increment", "make_rank", "make_factorial",
    "make_count_less_than", "make_cube_each_element", "make_cube_root", "make_round", "make_multiply_by_length",
    "make_increment_to_multiple_of_three", "make_sign", "make_cosine", "make_divide_by_length", "make_negation",
    "make_sine", "make_histogram", "make_element_double", "make_zero_even_indices", "make_tangent",
    "make_count_occurrences", "make_compute_median", "make_halve_second_half", "make_triple", "make_arctangent",
    "make_square_each_element", "make_check_power_of_n", "make_binarize", "make_average_first_last",
    "make_check_increasing", "make_identity", "make_apply_threshold", "make_replace_small_tokens",
    "make_swap_odd_index", "make_check_descending", "make_rotate_left", "make_remove_duplicates",
    "make_scale_by_max", "make_sum_with_next", "make_swap_elements", "make_one_if_equal_to_next",
    "make_swap_consecutive", "make_check_palindrome", "make_next_prime", "make_mask_sequence", "make_wrap",
    "make_alternate_elements", "make_check_last_two_equal", "make_insert_zeros", "make_last_element",
    "make_difference_to_next", "make_invert_if_sorted", "make_logarithm", "make_product_with_next",
    "make_check_multiple_of_first", "make_sum_of_last_two", "make_pairwise_sum", "make_polynomial",
    "make_flip_halves", "make_arcsine", "make_check_divisibility", "make_arccosine", "make_check_all_equal",
    "make_position", "make_set_to_median", "make_swap_min_max", "make_clip", "make_pairwise_max",
    "make_check_alternating", "make_exponential", "make_interleave_reverse", "make_element_divide",
    "make_set_to_index", "make_check_multiple_of_n", "make_swap_first_last", "make_test_at_least_two_equal",
    "make_reflect", "make_check_square", "make_count_prime_factors", "make_zero_if_less_than_previous",
    "make_element_subtract_constant", "make_check_prime", "make_index_parity",
]

# The release's reference RASP program for this task disagrees with its own ground-truth function (and with the
# task text "1 and n itself, also count as power of n"): pow_of_n(2, 1) returns 0. See TRACRBENCH.md section 5.
KNOWN_SPEC_MISMATCH = {"make_check_power_of_n"}


# ------------------------------------------------------------------------------------------------ the 57 programs
def test_57_of_101_test_programs():
    """Abstract: "GPT-4-turbo, with a 20-shot prompt and best-of-5 sampling, correctly implements only 57 out of
    101 test programs"."""
    test_set = tb.INDEX["test_set"]
    assert len(test_set) == 101
    successes = [name for name, row in test_set.items() if row["gpt4_turbo_success"]]
    assert len(successes) == 57
    assert sorted(successes) == tb.CASES


def test_pass_rate_and_difficulty_weighted_score():
    """Sec. 4.1: "gpt-4-turbo achieves the highest pass rate of 56%" ... "gpt-4-turbo achieving a score of 0.29
    (out of 1.0)". Sec. 4: the difficulty-weighted score "weights each success by the number of RASP functions in
    the program"."""
    rows = tb.INDEX["test_set"].values()
    assert round(100 * sum(r["gpt4_turbo_success"] for r in rows) / 101) == 56
    score = (sum(r["number_of_rasp_functions"] for r in rows if r["gpt4_turbo_success"])
             / sum(r["number_of_rasp_functions"] for r in rows))
    assert round(score, 2) == 0.29


def test_test_set_is_appendix_a():
    """Sec. 3: "we take 20 samples to use as examples in the prompt and use the remaining 101 samples as our test
    set"; Appendix A lists them."""
    assert len(APPENDIX_A) == len(set(APPENDIX_A)) == 101
    assert list(tb.INDEX["test_set"]) == APPENDIX_A
    assert set(tb.CASES) <= set(APPENDIX_A)


def test_difficulty_distribution():
    """Sec. 3: "most programs are quite easy, containing 3 to 10 RASP functions, but there is a long tail of more
    complex programs with up to 43 RASP function calls"."""
    counts = [r["number_of_rasp_functions"] for r in tb.INDEX["test_set"].values()]
    assert max(counts) == 43
    assert np.mean([3 <= c <= 10 for c in counts]) > 0.5


# ------------------------------------------------------------------------- Sec. 2: the five-stage verification
def random_lists(n=1000, seed=0):
    """Footnote 1: "The inputs are lists of random length between 1 and the maximum length selected for our
    compilation (which is 10)." Values from the compiler vocabulary {0, ..., 9}."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 10, size=rng.integers(1, tb.MAX_SEQ_LEN + 1)).tolist() for _ in range(n)]


@pytest.fixture(scope="module")
def inputs():
    return random_lists()


@pytest.mark.parametrize("name", tb.CASES)
def test_five_stage_pipeline(name, inputs):
    """Sec. 2: "A program M(P) is considered correct if it passes all five steps". Run on each benchmark program:
    1. "Compilation and execution", 2. "Output correctness ... using 1,000 input-output pairs generated by a
    manually written Python function", 3. "Tracr validation", 4. "Transformer weights compilation",
    5. "Compiled transformer correctness ... using the same 1,000 test input-output pairs from step 2"."""
    op = tb.make_program(name)
    rasp_out = [op(x) for x in inputs]                                         # 1
    ground_truth = tb.ground_truth_function(name)
    wrong = [x for x, y in zip(inputs, rasp_out) if not tb.outputs_match(y, ground_truth(x))]   # 2
    if name in KNOWN_SPEC_MISMATCH:
        assert wrong and all(1 in x for x in wrong)          # only inputs containing 1 (2**0) disagree
        assert op([1]) == [0] and ground_truth([1]) == [1]
    else:
        assert not wrong, wrong[:3]
    assert not [issue for x in inputs[:200] for issue in dynamic_validate(op, x)]   # 3
    case = tb.load_case(name)                                                  # 4
    model_out = tb.run_on_sequences(case.model, inputs)                       # 5
    assert all(tb.outputs_match(m, r) for m, r in zip(model_out, rasp_out))


@pytest.mark.parametrize("name", tb.CASES)
def test_transformerlens_model_matches_tracr_model(name, inputs):
    """Sec. 3: "we provide both the RASP programs and their corresponding compiled transformers as PyTorch models in
    Transformerlens". Our TransformerLens conversion must decode exactly like tracr's own compiled model."""
    case = tb.load_case(name)
    seqs = inputs[:20]
    tracr_out = [case.tracr.model.apply([tb.COMPILER_BOS] + x).decoded[1:] for x in seqs]
    assert all(tb.outputs_match(a, b) for a, b in zip(tb.run_on_sequences(case.model, seqs), tracr_out))


def test_compiler_settings():
    """Footnote 1: "the maximum length selected for our compilation (which is 10)"; the upstream pipeline compiles
    with vocab {0..9}, compiler_bos="BOS", mlp_exactness=1000."""
    case = tb.load_case("make_identity")
    assert case.model.cfg.n_ctx == 10 + 1                                      # + BOS
    assert set(case.tracr.model.input_encoder.encoding_map) == set(range(10)) | {"BOS", tb.COMPILER_PAD}


# ------------------------------------------------------------------------------------------------ paper examples
def test_figure2_index_parity():
    """Fig. 2: "Make a RASP program that replaces each element with the parity (0 for even, 1 for odd) of its
    index. Example: [5, 5, 5, 5] --> [0, 1, 0, 1]". (make_index_parity is not one of the 57; this checks the task
    format end to end with the release's reference program, copied verbatim from eval_data.json.)"""
    program = rasp.SequenceMap(lambda index, value: 0 if index % 2 == 0 else 1, rasp.indices, rasp.tokens)
    assert program([5, 5, 5, 5]) == [0, 1, 0, 1]
    case = tb.build_case("make_index_parity", program)
    assert tb.run_on_sequences(case.model, [[5, 5, 5, 5]]) == [[0, 1, 0, 1]]


def test_appendix_c_select_aggregate_selectorwidth_map_sequencemap():
    """Appendix C prompt: "If the rasp.tokens-sequence is [1, 2, 3, 4] the selector will look like this:
    [False, True, True, True] [False, False, True, True] [False, False, False, True] [False, False, False, False]"
    ... Aggregate: "[3, 3.5, 4, None]" ... SelectorWidth: "[3,2,1,0]" ... Map x*3+1: "[10, 7, 4, 1]" ...
    SequenceMap x*y+x: "sequenceMap_combination is [12, 9, 5, None]"."""
    x = [1, 2, 3, 4]
    greater_than_selector = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.GT)
    assert greater_than_selector(x) == [[False, True, True, True], [False, False, True, True],
                                        [False, False, False, True], [False, False, False, False]]
    output = rasp.Aggregate(greater_than_selector, rasp.tokens)
    assert output(x) == [3, 3.5, 4, None]
    count_gt = rasp.SelectorWidth(greater_than_selector)
    assert count_gt(x) == [3, 2, 1, 0]
    assert rasp.Map(lambda v: v * 3 + 1, count_gt)(x) == [10, 7, 4, 1]
    # The paper's comment list then says the last entry is 0 ("because 0 * None + 0 = 0"); RASP gives None.
    assert rasp.SequenceMap(lambda a, b: a * b + a, count_gt, output)(x) == [12, 9, 5, None]


def test_appendix_c_selectorwidth_compiles():
    """The Appendix C SelectorWidth example, compiled: the transformer outputs "[3,2,1,0]" on [1, 2, 3, 4]."""
    case = tb.build_case("count_gt", rasp.SelectorWidth(rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.GT)))
    assert tb.run_on_sequences(case.model, [[1, 2, 3, 4]]) == [[3, 2, 1, 0]]


def test_appendix_c_make_max_example_does_not_run_as_printed():
    """Appendix C's worked example claims "max([1,2,6,-2,1]) # returns [6,6,6,6,6]", but the printed program computes
    the sequence length with rasp.Map(lambda x: len(x), rasp.tokens), i.e. len() of a single token."""
    leq_count = rasp.SelectorWidth(rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.LEQ))
    sequence_length = rasp.Map(lambda x: len(x), rasp.tokens)
    max_sequence = rasp.Aggregate(rasp.Select(leq_count, sequence_length, rasp.Comparison.EQ), rasp.tokens)
    with pytest.raises(TypeError):
        max_sequence([1, 2, 6, -2, 1])


def make_sort_unique(vals, keys):  # Appendix B, verbatim
    smaller = rasp.Select(keys, keys, rasp.Comparison.LT)
    target_pos = rasp.SelectorWidth(smaller)
    sel_new = rasp.Select(target_pos, rasp.indices, rasp.Comparison.EQ)
    return rasp.Aggregate(sel_new, vals)


def make_sort(vals, keys, *, max_seq_len, min_key):  # Appendix B, verbatim
    keys = rasp.SequenceMap(lambda x, i: x + min_key * i / max_seq_len, keys, rasp.indices)
    return make_sort_unique(vals, keys)


def test_appendix_b_sort():
    """Appendix B: "a sorting algorithm in RASP would count, for each entry, the number of other entries smaller
    than itself and then use these counts to rearrange the original elements". Appendix B's make_sort handles
    duplicates, and so does the benchmark's make_sorting (compiled)."""
    x = [4, 3, 3, 4, 0, 9]
    assert make_sort(rasp.tokens, rasp.tokens, max_seq_len=10, min_key=1)(x) == sorted(x)
    assert make_sort_unique(rasp.tokens, rasp.tokens)([3, 1, 2]) == [1, 2, 3]
    assert tb.run_on_sequences(tb.load_case("make_sorting").model, [x]) == [sorted(x)]


def test_appendix_b_sorting_circuit():
    """The benchmark's make_sorting implements Appendix B's description as a circuit: a SequenceMap makes the keys
    unique, SelectorWidth counts the smaller entries, an Aggregate rearranges the elements."""
    ops = tb.load_case("make_sorting").gt_ops
    assert {k: [t for _, t in v] for k, v in ops.items()} == {
        "MLP0": ["SequenceMap"], "L1H0": ["SelectorWidth"], "MLP1": ["SelectorWidth"], "L2H0": ["Aggregate"]}


def appendix_b_primecheck(n):  # Appendix B, verbatim
    for i in range(2, int(n / 2)):
        if n % i == 0:
            return 0
    return 1


def test_appendix_b_primecheck_vs_benchmark_program():
    """Appendix B prints make_check_prime with a primecheck that loops over range(2, int(n/2)), which calls 0, 1, 4
    and 5 prime. The released make_check_prime weights were compiled from this version (verify_released.py); the
    benchmark compiles the release's corrected reference program, which matches the ground-truth function."""
    assert [appendix_b_primecheck(n) for n in range(10)] == [1, 1, 1, 1, 1, 1, 0, 1, 0, 0]
    primes = [0, 0, 1, 1, 0, 1, 0, 1, 0, 0]
    assert tb.make_program("make_check_prime")(list(range(10))) == primes
    assert tb.run_on_sequences(tb.load_case("make_check_prime").model, [list(range(10))]) == [primes]


@pytest.mark.parametrize("name,x,expected", [
    # Appendix A: "masks a sequence, replacing every element with 0 except the one at a specified index (make the
    # default index 1)" -- instruction example "[1, 2, 3], index=1 --> [0, 2, 0]".
    ("make_mask_sequence", [1, 2, 3], [0, 2, 0]),
    # Appendix A: "replaces tokens smaller than a threshold with zero (make the default threshold 2)" -- instruction
    # example "[1, 2, 3], threshold=2 --> [0, 2, 3]".
    ("make_replace_small_tokens", [1, 2, 3], [0, 2, 3]),
    # Appendix A: "binarizes elements based on a threshold (make the default threshold 3)" -- "[1, 4, 3, 2],
    # threshold=3 --> [0, 1, 1, 0]".
    ("make_binarize", [1, 4, 3, 2], [0, 1, 1, 0]),
    # Appendix A: "sets every third element to zero" -- "[1, 2, 3, 4, 5, 6] --> [1, 2, 0, 4, 5, 0]".
    ("make_zero_every_third", [1, 2, 3, 4, 5, 6], [1, 2, 0, 4, 5, 0]),
    # Appendix A: "clips each element to be within a range (make the default range [2, 7])" -- "[1, 5, 8],
    # range=[2, 7] --> [2, 5, 7]".
    ("make_clip", [1, 5, 8], [2, 5, 7]),
])
def test_appendix_a_defaults(name, x, expected):
    """Programs with parameters must use the default stated in Appendix A. (The released weights for
    make_mask_sequence and make_replace_small_tokens use index 0 / threshold 3 instead; see TRACRBENCH.md.)"""
    assert tb.make_program(name)(x) == expected
    assert tb.run_on_sequences(tb.load_case(name).model, [x]) == [expected]


# ------------------------------------------------------------------- the released transformers (optional, cached)
RELEASED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "upstream_cache", "dataset")


@pytest.mark.skipif(not os.path.isdir(RELEASED), reason="run verify_released.py once to download the release")
def test_released_transformers():
    """Sec. 3: "we provide both the RASP programs and their corresponding compiled transformers". Our compilation
    reproduces the released weights exactly (except W_U); the released make_check_prime is Appendix B's primecheck."""
    from benchmarks.tracrbench.verify_released import released_state_dict

    def max_diff(model, name):
        theirs, ours = released_state_dict(os.path.join(RELEASED, name, "tl_model.pt")), model.state_dict()
        keys = [k for k in theirs if k in ours and theirs[k].is_floating_point() and not k.startswith("unembed")]
        return max(float((theirs[k] - ours[k]).abs().max()) for k in keys)

    for name in ["make_sorting", "make_first_element", "make_remove_duplicates", "make_count_less_than"]:
        assert max_diff(tb.load_case(name).model, name) == 0
    assert max_diff(tb.load_case("make_check_prime").model, "make_check_prime") > 0
    appendix_b = tb.build_case("appendix_b", rasp.Map(lambda x: appendix_b_primecheck(x), rasp.tokens))
    assert max_diff(appendix_b.model, "make_check_prime") == 0
