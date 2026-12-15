"""Integration tests: the TracrBench adapter plugs into the repo's benchmark-agnostic methods/ and evaluation/."""
import networkx as nx
import numpy as np
import pytest
import torch as t

from benchmarks.interpbench import interpbench as ib
from benchmarks.tracrbench import tracrbench as tb
from evaluation import components
from methods.cf_shapley import cf_shapley


def test_cases_and_program_modules():
    assert len(tb.CASES) == 57 and tb.CASES == sorted(set(tb.CASES))
    for name in tb.CASES:
        assert isinstance(tb.make_program(name), tb.rasp.SOp)
        assert callable(tb.ground_truth_function(name))


@pytest.mark.parametrize("name", ["make_sorting", "make_remove_duplicates", "make_identity"])
def test_player_labels_shared_with_methods(name):
    """GT labels, CF Shapley players and evaluation/components all use L{l}H{h} / MLP{l} in forward order."""
    model = tb.load_case(name).model
    labels = [lab for lab, _, _ in cf_shapley.get_players(model)]
    assert labels == components.all_components(model.cfg.n_layers, model.cfg.n_heads)
    assert tb.load_case(name).gt <= set(labels)


def test_get_inputs():
    case, clean, corrupt = tb.get_inputs("make_rank", n_samples=7, seed=3)
    bos = case.model.tracr_input_encoder.encoding_map[tb.COMPILER_BOS]
    assert clean.shape == corrupt.shape == (7, tb.MAX_SEQ_LEN + 1)
    assert (clean[:, 0] == bos).all() and (clean[:, 1:] != bos).all()
    assert not t.equal(clean, corrupt)
    assert t.equal(tb.get_inputs("make_rank", n_samples=7, seed=3)[1], clean)       # reproducible
    _, all_clean, all_corrupt = tb.get_inputs("make_rank", n_samples=3, pairing="all")
    assert all_clean.shape == all_corrupt.shape == (9, tb.MAX_SEQ_LEN + 1)


@pytest.mark.parametrize("name", tb.CASES)
def test_gt_edges_form_a_circuit(name):
    """Every GT component lies on a path from the embeddings to the output."""
    case = tb.load_case(name)
    g = nx.DiGraph(case.gt_edges)
    assert nx.is_directed_acyclic_graph(g)
    sources = {"embed", "pos_embed"} & set(g)
    for comp in case.gt:
        assert nx.has_path(g, comp, "output")
        assert any(nx.has_path(g, s, comp) for s in sources)


def test_constant_components():
    """With fixed-length inputs the length (SelectorWidth of an all-true selector) is the same for every input."""
    case, clean, corrupt = tb.get_inputs("make_divide_by_length", n_samples=50)
    assert tb.constant_components(case.model, t.cat([clean, corrupt]), sorted(case.gt)) == ["L0H0", "MLP0"]
    case, clean, corrupt = tb.get_inputs("make_sorting", n_samples=50)
    assert tb.constant_components(case.model, t.cat([clean, corrupt]), sorted(case.gt)) == []


@pytest.mark.parametrize("name", ["make_sorting", "make_first_element", "make_check_multiple_of_first"])
def test_cf_shapley_on_tracrbench(name):
    """No-op components are null players (phi = 0 up to float round-off); so are GT components constant on the
    inputs; every other GT component gets a positive share. The method's own checks (consistency, full patch,
    efficiency) run inside."""
    case, clean, corrupt = tb.get_inputs(name, n_samples=64)
    r = cf_shapley.compute(case.model, clean, corrupt, case.is_categorical(), n_bootstrap=10, verbose=False,
                           nte_fn=cf_shapley.kl_divergence if case.is_categorical() else None)
    phi = dict(zip(r["players"], r["phi"]))
    constant = set(tb.constant_components(case.model, t.cat([clean, corrupt]), sorted(case.gt)))
    for comp in case.ground_truth.no_ops + sorted(constant):
        assert abs(phi[comp]) < 1e-9 * r["v_all"], (comp, phi[comp])
    for comp in case.gt - constant:
        assert phi[comp] > 1e-4 * r["v_all"], (comp, phi[comp])


def test_acdc_on_tracrbench(tmp_path):
    """Upstream ACDC (AutoCircuit) runs on a compiled TracrBench model and finds the GT at a small threshold."""
    from benchmarks.tracrbench import run_acdc
    case, clean, corrupt = tb.get_inputs("make_count_less_than", n_samples=100)
    nodes = run_acdc.acdc_nodes(case, clean, corrupt, 0.01, 1234, str(tmp_path), 2)
    assert nodes == case.gt == {"L0H0", "MLP0"}


def test_component_naming_moved_to_evaluation():
    """interpbench still exposes component_of / circuit_components (now in evaluation/components.py)."""
    assert ib.component_of is components.component_of
    assert ib.circuit_components is components.circuit_components
    assert components.component_of("blocks.2.attn.hook_result[1]") == "L2H1"
    assert components.component_of("blocks.0.hook_mlp_out") == "MLP0"
    assert components.component_of("hook_embed") is None


def test_case_table_matches_paper_difficulty():
    """Sanity: the number of compiled ops per case grows with the paper's difficulty measure (#RASP functions)."""
    n_rasp = [tb.program_info(n)["number_of_rasp_functions"] for n in tb.CASES]
    n_gt = [len(tb.load_case(n).gt) for n in tb.CASES]
    assert np.corrcoef(n_rasp, n_gt)[0, 1] > 0.5
