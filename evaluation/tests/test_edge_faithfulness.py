"""Tests of the edge-level faithfulness evaluator (evaluation/edge_faithfulness.py) on tiny float64 models."""
import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from evaluation.edge_faithfulness import EdgeCircuitEvaluator, component_circuit_edges  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402
from methods.eap import eap  # noqa: E402


def tiny(normalization="LN", attn_only=False, seed=0):
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=2, n_heads=2, d_model=8, d_head=4, d_mlp=None if attn_only else 16, d_vocab=7, n_ctx=6,
        act_fn=None if attn_only else "gelu", attn_only=attn_only, normalization_type=normalization, seed=seed,
        dtype=t.float64, device="cpu")
    m = transformer_lens.HookedTransformer(cfg)
    m.eval()
    return m


def tokens(n, seed):
    return t.randint(0, 7, (n, 6), generator=t.Generator().manual_seed(seed))


def metric(logits, pair_index=None):
    return logits[:, -1, 2] - logits[:, -1, 5]


@pytest.mark.parametrize("normalization,attn_only", [("LN", False), (None, False), ("LN", True)])
def test_all_edges_is_clean_and_no_edges_is_corrupted(normalization, attn_only):
    """Keeping every edge reproduces the clean run (faithfulness 1); keeping none reproduces the corrupted run
    (faithfulness 0), as the paper states."""
    model = tiny(normalization, attn_only)
    ev = EdgeCircuitEvaluator(model, tokens(5, 1), tokens(5, 2), metric)
    full, empty = ev.evaluate(eap.edge_list(model)), ev.evaluate([])
    assert full["metric"] == pytest.approx(ev.b, abs=1e-10) and full["faithfulness"] == pytest.approx(1, abs=1e-9)
    assert empty["metric"] == pytest.approx(ev.b_corrupt, abs=1e-10) and empty["faithfulness"] == pytest.approx(0, abs=1e-9)


def test_one_edge_removed_equals_patching_that_edge():
    """Dropping one addition edge equals replacing only that sender's term in that receiver's input with its
    corrupted value (independent hook implementation)."""
    model = tiny(seed=3)
    clean, corrupt = tokens(4, 3), tokens(4, 4)
    ev = EdgeCircuitEvaluator(model, clean, corrupt, metric)
    edges = eap.edge_list(model)
    rng = np.random.default_rng(0)
    for i in rng.choice([j for j, e in enumerate(edges) if e.kind == "addition"], 8, replace=False):
        e = edges[i]
        with eap._graph_hooks_on(model), t.no_grad():
            _, cache = model.run_with_cache(corrupt)
            live = {}
            s_h = e.sender_index[2] if len(e.sender_index) == 3 else None
            r_h = e.receiver_index[2] if len(e.receiver_index) == 3 else None

            def keep(a, hook):
                live[hook.name] = a.clone()

            def swap(a, hook):
                c, v = cache[e.sender], live[e.sender]
                d = (c - v) if s_h is None else (c[:, :, s_h] - v[:, :, s_h])
                a = a.clone()
                if r_h is None:
                    a += d
                else:
                    a[:, :, r_h] += d
                return a
            expected = float(metric(model.run_with_hooks(clean, fwd_hooks=[(e.sender, keep), (e.receiver, swap)])).mean())
        got = ev.evaluate([f for j, f in enumerate(edges) if j != i])["metric"]
        assert got == pytest.approx(expected, abs=1e-10), e


def test_component_circuit_equals_patching_the_dropped_components():
    """The edge circuit of a set of components gives the same metric as patching every dropped head input and MLP
    to its corrupted value (cf_shapley.RowPatcher), for random component sets."""
    model = tiny(seed=5)
    clean, corrupt = tokens(4, 5), tokens(4, 6)
    ev = EdgeCircuitEvaluator(model, clean, corrupt, metric)
    players = cf_shapley.get_qkv_players(model)
    labels = [p[0] for p in players]
    patcher = cf_shapley.RowPatcher(model, players, clean, corrupt, lambda out, c, r: metric(out))
    rng = np.random.default_rng(1)
    for _ in range(6):
        keep = {lab for lab in labels if rng.random() < 0.5}
        if rng.random() < 0.5:                                   # also try whole-head labels
            keep |= {lab.split(".")[0] for lab in labels if lab.endswith(".q") and rng.random() < 0.3}
        dropped = t.tensor([not (lab in keep or lab.split(".")[0] in keep) for lab in labels])
        with t.no_grad():
            expected = float(patcher.values(t.arange(4), dropped[None].expand(4, -1)).double().mean())
        got = ev.evaluate(component_circuit_edges(model, keep))["metric"]
        assert got == pytest.approx(expected, abs=1e-10)
