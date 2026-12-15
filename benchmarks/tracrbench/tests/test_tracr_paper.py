"""Unit tests from the Tracr paper (Lindner et al., 2023, arXiv:2301.05062).

These check that the compiler behaves as the paper describes and that the adapter's ground truth (which RASP
operation sits in which head / MLP, which components are no-ops) matches the paper's own worked examples.
TRACRBENCH.md section 7 lists every test with the full quote.
"""
import itertools

import pytest
import torch as t
from tracr.compiler import nodes
from tracr.rasp import rasp

from benchmarks.tracrbench import tracrbench as tb


def op_types(case):
    return {comp: [kind for _, kind in ops] for comp, ops in case.gt_ops.items()}


# ----------------------------------------------------------------------------------------------- Sec. 2.2 RASP
def test_sec22_sops_and_elementwise():
    """Sec. 2.2: "tokens("hello") = [h, e, l, l, o], and indices("hello") = [0, 1, 2, 3, 4]" ... "we can compute
    (3*indices)("hello") = [0, 3, 6, 9, 12]"."""
    assert rasp.tokens("hello") == list("hello")
    assert rasp.indices("hello") == [0, 1, 2, 3, 4]
    assert (3 * rasp.indices)("hello") == [0, 3, 6, 9, 12]


def test_sec22_select_aggregate():
    """Sec. 2.2: select(indices, [1, 0, 2], <)("abc") is the matrix [[1,0,0],[0,0,0],[1,1,0]] ("p(x, y) = x < y, where
    x comes from indices, and y comes from the constant s-op [1, 0, 2]"), and aggregate of that matrix with
    [10, 20, 30] is "[10, 0, 15]"."""
    selector = rasp.Select(rasp.indices, rasp.ConstantSOp([1, 0, 2]), rasp.Comparison.LT)
    assert selector("abc") == [[True, False, False], [False, False, False], [True, True, False]]
    aggregate = rasp.numerical(rasp.Aggregate(selector, rasp.ConstantSOp([10, 20, 30]), default=0))
    assert aggregate("abc") == [10, 0, 15]


# --------------------------------------------------------------------------- Fig. 2 / Sec. 4.1 / App. C frac_prevs
def make_frac_prevs():
    """Fig. 2: is_x = (tokens == "x"); prevs = select(indices, indices, <=); frac_prevs = aggregate(prevs, is_x)."""
    is_x = rasp.numerical(rasp.Map(lambda tok: tok == "x", rasp.tokens)).named("is_x")
    prevs = rasp.Select(rasp.indices, rasp.indices, rasp.Comparison.LEQ).named("prevs")
    return rasp.numerical(rasp.Aggregate(prevs, is_x, default=0)).named("frac_prevs")


@pytest.fixture(scope="module")
def frac_prevs():
    # Fig. 2 shows tokens {a, b, c, x} and indices 0..4 for the input "<bos>xacx".
    return tb.build_case("frac_prevs", make_frac_prevs(), vocab={"a", "b", "c", "x"}, max_seq_len=5,
                         compiler_bos="bos")


def test_fig2_residual_stream(frac_prevs):
    """Sec. 4.1: "The compiled frac_prevs model has a 14-dimensional residual stream, but it uses 12 out of these
    for the input embeddings. The remaining two dimensions contain ... is_x and frac_prevs"."""
    labels = frac_prevs.model.residual_stream_labels
    assert frac_prevs.model.cfg.d_model == len(labels) == 14
    inputs = [lab for lab in labels if lab.startswith(("tokens:", "indices:")) or lab == "one"]
    assert len(inputs) == 12
    assert sorted(set(labels) - set(inputs)) == sorted(frac_prevs.ground_truth.writes["MLP0"] |
                                                       frac_prevs.ground_truth.writes["L1H0"])


def test_fig2_layers_and_ground_truth(frac_prevs):
    """Fig. 2: "Attn 1 is a no-op, MLP 1 computes the indicator variable is_x, Attn 2 implements the select-aggregate
    operation to compute frac_prevs, and MLP 2 is a no-op again." Sec. 4.1: "the compiled model has four layers,
    with the first and last layers being no-ops"."""
    assert frac_prevs.model.cfg.n_layers == 2 and frac_prevs.model.cfg.n_heads == 1   # Attn, MLP, Attn, MLP
    assert frac_prevs.gt == {"MLP0", "L1H0"}
    assert frac_prevs.ground_truth.no_ops == ["L0H0", "MLP1"]
    assert op_types(frac_prevs) == {"MLP0": ["Map"], "L1H0": ["Aggregate"]}
    assert frac_prevs.gt_edges == {("embed", "MLP0"), ("MLP0", "L1H0"), ("pos_embed", "L1H0"), ("L1H0", "output")}


def test_fig2_no_ops_have_zero_weights(frac_prevs):
    """Fig. 4(c): "the assembled model which has two no-op components because models blocks always need to have one
    attention and one MLP layer"."""
    blocks = frac_prevs.model.blocks
    assert blocks[0].attn.W_O.abs().sum() == 0 and blocks[1].mlp.W_out.abs().sum() == 0
    assert blocks[0].mlp.W_out.abs().sum() > 0 and blocks[1].attn.W_O.abs().sum() > 0


def test_appendix_c_frac_prevs_output(frac_prevs):
    """App. C: Attn 2 "writes values between 0 and 1 in all token positions except for the BOS token position. For
    this example the result will be [1, 1/2, 1/3, 1/2]" (input [bos, x, a, c, x])."""
    tokens = t.tensor([frac_prevs.model.tracr_input_encoder.encode(["bos", "x", "a", "c", "x"])])
    assert not frac_prevs.is_categorical()
    out = frac_prevs.model(tokens)[0, 1:, 0]
    assert t.allclose(out, t.tensor([1, 1 / 2, 1 / 3, 1 / 2]), atol=1e-4)


def test_fig4_value_set_inference():
    """Fig. 4(a), frac_prevs "with a input vocabulary {"x", "y"} and context size 3": tokens {"x", "y"},
    indices {0, 1, 2}, is_x {0, 1}, frac_prevs {0, 1/3, 2/3, 1/2, 1}. Sec. 3, step 2: the annotation "uses simple
    heuristics that ensure we find a superset of the values".
    Tracr's heuristic for a numerical mean is {v / n : v in {0, 1}, n <= 3}, which misses 2/3; the compiled attention
    head still outputs 2/3 (the value set only matters for MLPs reading frac_prevs)."""
    case = tb.build_case("frac_prevs3", make_frac_prevs(), vocab={"x", "y"}, max_seq_len=3, compiler_bos="bos")
    value_sets = {n: d[nodes.VALUE_SET] for n, d in case.tracr.graph.nodes(data=True) if nodes.VALUE_SET in d}
    by_kind = {type(case.tracr.graph.nodes[n][nodes.EXPR]).__name__: v for n, v in value_sets.items()}
    assert by_kind["TokensType"] == {"x", "y"}
    assert by_kind["IndicesType"] == {0, 1, 2}
    assert by_kind["Map"] == {0, 1}
    assert by_kind["Aggregate"] == {0, 1 / 3, 1 / 2, 1}                      # paper: {0, 1/3, 2/3, 1/2, 1}
    tokens = t.tensor([case.model.tracr_input_encoder.encode(["bos", "x", "x", "y"])])
    assert t.allclose(case.model(tokens)[0, 1:, 0], t.tensor([1, 1, 2 / 3]), atol=1e-4)


# ------------------------------------------------------------------------------------------- Fig. 5 sort_unique
def make_sort_unique():
    """Fig. 5: smaller = select(tokens, tokens, <); target_pos = selector_width(smaller);
    sel_sort = select(target_pos, indices, ==); sort = aggregate(sel_sort, tokens)."""
    smaller = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.LT).named("smaller")
    target_pos = rasp.SelectorWidth(smaller).named("target_pos")
    sel_sort = rasp.Select(target_pos, rasp.indices, rasp.Comparison.EQ).named("sel_sort")
    return rasp.Aggregate(sel_sort, rasp.tokens).named("sort")


def test_fig5_sort_unique():
    """Fig. 5: "Attn 1 and MLP 1 implement the selector_width primitive ... which the program uses to compute the
    target position for each token. Attn 2 moves the tokens to the desired position, and MLP 2 is a no-op." Input
    "bos 3 5 4 2" (tokens 1..5)."""
    case = tb.build_case("sort_unique", make_sort_unique(), vocab={1, 2, 3, 4, 5}, max_seq_len=5, compiler_bos="bos")
    assert case.gt == {"L0H0", "MLP0", "L1H0"} and case.ground_truth.no_ops == ["MLP1"]
    assert op_types(case) == {"L0H0": ["SelectorWidth"], "MLP0": ["SelectorWidth"], "L1H0": ["Aggregate"]}
    assert case.gt_edges == {("embed", "L0H0"), ("L0H0", "MLP0"), ("MLP0", "L1H0"), ("pos_embed", "L1H0"),
                             ("embed", "L1H0"), ("L1H0", "output")}
    # Fig. 5's residual stream has a dimension "target_pos_80_selector_width_attn_output" (the id differs).
    assert any(lab.endswith("_selector_width_attn_output") for lab in case.model.residual_stream_labels)
    assert tb.run_on_sequences(case.model, [[3, 5, 4, 2]]) == [[2, 3, 4, 5]]


# --------------------------------------------------------------------------------- App. D.2 selector width
def test_appendix_d2_selector_width_head_computes_one_over_one_plus_w():
    """App. D.2: selector width compiles to "an attention layer and an MLP layer. The attention layer ... uses the
    BOS token as value input, resulting in the attention head computing x = 1/(1 + w) where w is the desired
    selector width output. The next MLP layer then computes w = 1/x - 1". Checked on the benchmark program
    make_count_less_than."""
    case = tb.load_case("make_count_less_than")
    assert op_types(case) == {"L0H0": ["SelectorWidth"], "MLP0": ["SelectorWidth"]}
    seqs = tb.sample_sequences(50, seed=3)
    tokens = tb.encode(case.model, seqs)
    _, cache = case.model.run_with_cache(tokens)
    labels = case.model.residual_stream_labels
    dim = next(i for i, lab in enumerate(labels) if lab.endswith("_selector_width_attn_output"))
    x = cache["blocks.0.attn.hook_result"][:, 1:, 0, dim]                    # head output, non-BOS positions
    w = t.tensor([[sum(o < v for o in s) for v in s] for s in seqs], dtype=t.float32)
    assert t.allclose(x, 1 / (1 + w), atol=1e-3)
    assert tb.run_on_sequences(case.model, seqs) == [[int(v) for v in row] for row in w]


# ----------------------------------------------------------------------- Sec. 3: the compilation steps
def test_step3_consecutive_elementwise_ops_are_combined():
    """Sec. 3, step 3: "we combine consecutive elementwise operations into a single s-op". make_binarize applies two
    Maps (x >= 3, then bool -> int) and make_zero_every_third two Maps on indices; each pair is one Map in one MLP."""
    assert op_types(tb.load_case("make_binarize")) == {"MLP0": ["Map"]}
    assert op_types(tb.load_case("make_zero_every_third")) == {"MLP0": ["Map"], "MLP1": ["SequenceMap"]}


def test_step6_parallel_mlps_are_combined():
    """Sec. 3, step 6: "we combine parallel MLP layers into a single layer and parallel attention heads into a single
    layer". make_sum_digits computes tens_place and ones_place in parallel: both Maps live in MLP0."""
    case = tb.load_case("make_sum_digits")
    assert op_types(case) == {"MLP0": ["Map", "Map"], "MLP1": ["SequenceMap"]}
    assert case.gt_edges == {("embed", "MLP0"), ("MLP0", "MLP1"), ("MLP1", "output")}


@pytest.mark.parametrize("name", tb.CASES)
def test_step5_each_sop_has_its_own_subspace(name):
    """Sec. 3, step 5: "we embed each s-op in its own orthogonal subspace, which is reserved for its sole use
    throughout the entire network". Two components only write the same variable for selector width (App. D.2: the
    MLP "cleans" the head's helper dimension)."""
    writes = tb.load_case(name).ground_truth.writes
    for a, b in itertools.combinations(writes, 2):
        shared = writes[a] & writes[b]
        assert all(v.endswith("_selector_width_attn_output") for v in shared), (a, b, shared)


@pytest.mark.parametrize("name", tb.CASES)
def test_ground_truth_is_exactly_the_nonzero_components(name):
    """Sec. 3, step 4/5: the compiler allocates every RASP operation to a layer and pads the alternating
    attention/MLP architecture with no-ops (Fig. 4(c)). So the ground truth is exactly the components with nonzero
    weights, and every no-op is an all-zero component."""
    case = tb.load_case(name)
    for layer, block in enumerate(case.model.blocks):
        for head in range(case.model.cfg.n_heads):
            assert (f"L{layer}H{head}" in case.gt) == bool(block.attn.W_O[head].abs().sum() > 0)
        assert (f"MLP{layer}" in case.gt) == bool(block.mlp.W_out.abs().sum() > 0)


def test_fig9_sort_with_duplicates_layout():
    """Fig. 9 (sort with duplicates): "Attn 1 is a no-op, MLP 1 adds a small multiple of indices to the keys, and the
    rest of the model essentially implements sort_unique". The benchmark's make_sorting compiles to exactly this
    layout, with input "bos 4 3 3 4"."""
    case = tb.load_case("make_sorting")
    assert case.model.cfg.n_layers == 3
    assert case.ground_truth.no_ops == ["L0H0", "MLP2"]
    assert op_types(case) == {"MLP0": ["SequenceMap"], "L1H0": ["SelectorWidth"], "MLP1": ["SelectorWidth"],
                              "L2H0": ["Aggregate"]}
    assert tb.run_on_sequences(case.model, [[4, 3, 3, 4]]) == [[3, 3, 4, 4]]


def test_appendix_b_bos_is_default_attention_target():
    """App. B: "we use the BOS token as a "default" position to attend to: it is attended to iff no other token is".
    make_first_element selects index 0 only, so every query attends (almost) fully to position 1, never to BOS."""
    case = tb.load_case("make_first_element")
    tokens = tb.encode(case.model, tb.sample_sequences(20, seed=5))
    _, cache = case.model.run_with_cache(tokens)
    pattern = cache["blocks.1.attn.hook_pattern"][:, 0, 1:]                  # [batch, query (non-BOS), key]
    assert t.allclose(pattern[:, :, 1], t.ones_like(pattern[:, :, 1]), atol=1e-3)
    assert pattern[:, :, 0].max() < 1e-3
