"""Tests of CF Shapley with edges as players (get_edge_players, EdgeRowPatcher), on tiny float64 models."""
import itertools

import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from evaluation.edge_faithfulness import EdgeCircuitEvaluator  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402
from methods.cf_shapley.shapley import shapley_values  # noqa: E402


def tiny(n_layers=2, n_heads=2, attn_only=False, normalization="LN", seed=0):
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=n_layers, n_heads=n_heads, d_model=8, d_head=4, d_mlp=None if attn_only else 16, d_vocab=7, n_ctx=6,
        act_fn=None if attn_only else "gelu", attn_only=attn_only, normalization_type=normalization, seed=seed,
        dtype=t.float64, device="cpu")
    m = transformer_lens.HookedTransformer(cfg)
    m.eval()
    return m


def tokens(n, seed):
    return t.randint(0, 7, (n, 6), generator=t.Generator().manual_seed(seed))


def logit_diff(logits):
    return logits[:, -1, 2] - logits[:, -1, 5]


def nte(patched, clean, pair_index):
    """Eq. 5 with Y = the logit difference: clean minus patched."""
    return logit_diff(clean) - logit_diff(patched)


def test_row_patcher_equals_edge_evaluator():
    """Patching a coalition of edges in one row gives the same NTE as the faithfulness evaluator with every other
    edge kept, row by row."""
    model = tiny(seed=1)
    clean, corrupt = tokens(4, 1), tokens(4, 2)
    players = cf_shapley.get_edge_players(model)
    patcher = cf_shapley.EdgeRowPatcher(model, players, clean, corrupt, nte)
    rng = np.random.default_rng(0)
    rows = t.from_numpy(rng.integers(0, 4, 12))
    masks = t.from_numpy(rng.random((12, len(players))) < rng.random((12, 1)))
    with t.no_grad():
        got = patcher.values(rows, masks)
    for r in range(12):
        p = int(rows[r])
        ev = EdgeCircuitEvaluator(model, clean[p:p + 1], corrupt[p:p + 1], lambda lg, i: logit_diff(lg))
        kept = [players[j][1] for j in range(len(players)) if not masks[r, j]]
        assert float(got[r]) == pytest.approx(ev.b - ev.evaluate(kept)["metric"], abs=1e-10)


def test_empty_and_full_coalitions():
    """No edges patched: NTE 0. All edges patched: the corrupted run, so NTE = LD(x) - LD(x')."""
    model = tiny(seed=2)
    clean, corrupt = tokens(5, 3), tokens(5, 4)
    players = cf_shapley.get_edge_players(model)
    patcher = cf_shapley.EdgeRowPatcher(model, players, clean, corrupt, nte)
    with t.no_grad():
        none = patcher.values(t.arange(5), t.zeros(5, len(players), dtype=t.bool))
        full = patcher.values(t.arange(5), t.ones(5, len(players), dtype=t.bool))
        expected = logit_diff(model(clean)) - logit_diff(model(corrupt))
    assert none.abs().max() < 1e-12
    np.testing.assert_allclose(full.numpy(), expected.numpy(), atol=1e-10)


def test_exact_shapley_on_eight_edges_and_monte_carlo():
    """A 1-layer, 1-head attention-only model has 8 edges (embedding -> q/k/v inputs, 3 internal edges, embedding and
    head -> final residual stream), so all 256 coalitions can be enumerated. Exact Shapley values sum to v(all);
    compute_monte_carlo with edge players is within 4 se_mc of them."""
    model = tiny(n_layers=1, n_heads=1, attn_only=True, seed=3)
    clean, corrupt = tokens(6, 5), tokens(6, 6)
    players = cf_shapley.get_edge_players(model)
    assert len(players) == 8
    patcher = cf_shapley.EdgeRowPatcher(model, players, clean, corrupt, nte)
    n = len(players)
    masks = t.tensor([[(m >> i) & 1 for i in range(n)] for m in range(2 ** n)], dtype=t.bool)
    with t.no_grad():
        v = np.stack([patcher.values(t.full((2 ** n,), p), masks).numpy() for p in range(6)])   # (pairs, 2^n)
    exact = shapley_values(v.mean(0))
    assert exact.sum() == pytest.approx(v.mean(0)[-1], abs=1e-10)
    mc = cf_shapley.compute_monte_carlo(model, clean, corrupt, False, n_samples=400, pair_batch=3, row_batch=512,
                                        n_bootstrap=10, verbose=False, nte_fn=nte, players=players,
                                        patcher_cls=cf_shapley.EdgeRowPatcher)
    assert mc["players"] == [p[0] for p in players]
    assert mc["v_all"] == pytest.approx(v.mean(0)[-1], abs=1e-10)
    assert (np.abs(mc["phi"] - exact) <= 4 * mc["se_mc"] + 1e-9).all()


def test_consistent_with_component_players():
    """Patching every edge into a head's query input equals patching that q/k/v player; patching all of a head's
    incoming and internal edges equals patching the whole head."""
    model = tiny(seed=4)
    clean, corrupt = tokens(3, 7), tokens(3, 8)
    players = cf_shapley.get_edge_players(model)
    edge_p = cf_shapley.EdgeRowPatcher(model, players, clean, corrupt, nte)
    qkv = cf_shapley.get_qkv_players(model)
    comp_p = cf_shapley.RowPatcher(model, qkv, clean, corrupt, nte)
    labels = [p[0] for p in players]
    into_q = t.tensor([lab.endswith("->L1H0.q") for lab in labels])                 # all edges into L1H0's query input
    whole = t.tensor([lab.endswith(("->L1H1.q", "->L1H1.k", "->L1H1.v")) for lab in labels])
    with t.no_grad():
        for edge_mask, comp in ((into_q, {"L1H0.q"}), (whole, {"L1H1.q", "L1H1.k", "L1H1.v"})):
            got = edge_p.values(t.arange(3), edge_mask[None].expand(3, -1))
            cm = t.tensor([p[0] in comp for p in qkv])[None].expand(3, -1)
            np.testing.assert_allclose(got.numpy(), comp_p.values(t.arange(3), cm).numpy(), atol=1e-10)


def test_null_edges():
    """A head that writes nothing (W_O = 0): every edge out of it has phi = 0 and Var[Delta] = 0."""
    model = tiny(seed=5)
    with t.no_grad():
        model.blocks[0].attn.W_O[1].zero_()
    players = cf_shapley.get_edge_players(model)
    r = cf_shapley.compute_monte_carlo(model, tokens(4, 9), tokens(4, 10), False, n_samples=3, row_batch=256,
                                       n_bootstrap=10, verbose=False, nte_fn=nte, players=players,
                                       patcher_cls=cf_shapley.EdgeRowPatcher)
    dead = [i for i, lab in enumerate(r["players"]) if lab.startswith("L0H1->")]
    assert dead and np.allclose(r["phi"][dead], 0, atol=1e-12) and np.allclose(r["delta_var"][dead], 0, atol=1e-20)
    assert np.abs(r["phi"]).max() > 1e-4


def test_restricted_game():
    """With components {L1H0, MLP0}: only edges between them, the embedding and the final residual stream (and
    L1H0's internal edges) are players, and edges outside the game are never patched."""
    model = tiny(seed=6)
    clean, corrupt = tokens(3, 11), tokens(3, 12)
    players = cf_shapley.get_edge_players(model, components={"L1H0", "MLP0"})
    labels = {p[0] for p in players}
    assert "L0H0->out" not in labels and "MLP0->L1H0.q" in labels and "emb->MLP0" in labels
    assert "L1H0.q_input->L1H0.q" in labels and "L1H0->out" in labels and "MLP1->out" not in labels
    patcher = cf_shapley.EdgeRowPatcher(model, players, clean, corrupt, nte)
    with t.no_grad():
        got = patcher.values(t.arange(3), t.ones(3, len(players), dtype=t.bool))
    ev = EdgeCircuitEvaluator(model, clean, corrupt, lambda lg, i: logit_diff(lg))
    player_keys = {tuple(p[1][:4]) for p in players}
    kept = [e for e in ev.edges if tuple(e[:4]) not in player_keys]
    for p in range(3):
        ev_p = EdgeCircuitEvaluator(model, clean[p:p + 1], corrupt[p:p + 1], lambda lg, i: logit_diff(lg))
        assert float(got[p]) == pytest.approx(ev_p.b - ev_p.evaluate(kept)["metric"], abs=1e-10)


def test_device_draws_match_exact():
    """Groups drawn on the model's device (draws="device", the same per-player scheme) give Monte Carlo estimates
    within 4 se_mc of the exact Shapley values, for the 8-edge game."""
    model = tiny(n_layers=1, n_heads=1, attn_only=True, seed=3)
    clean, corrupt = tokens(6, 5), tokens(6, 6)
    players = cf_shapley.get_edge_players(model)
    patcher = cf_shapley.EdgeRowPatcher(model, players, clean, corrupt, nte)
    n = len(players)
    masks = t.tensor([[(m >> i) & 1 for i in range(n)] for m in range(2 ** n)], dtype=t.bool)
    with t.no_grad():
        v = np.stack([patcher.values(t.full((2 ** n,), p), masks).numpy() for p in range(6)])
    exact = shapley_values(v.mean(0))
    mc = cf_shapley.compute_monte_carlo(model, clean, corrupt, False, n_samples=400, pair_batch=3, row_batch=512,
                                        n_bootstrap=0, verbose=False, nte_fn=nte, players=players,
                                        patcher_cls=cf_shapley.EdgeRowPatcher, draws="device", player_chunk=3)
    assert mc["phi_ci95"] is None
    assert (np.abs(mc["phi"] - exact) <= 4 * mc["se_mc"] + 1e-9).all()


def test_device_draws_component_game():
    """draws="device" also works with component players (RowPatcher) and agrees with the numpy draws within their
    sampling error."""
    model = tiny(seed=7)
    model.set_use_attn_result(True)                      # whole-head players patch each head's output
    clean, corrupt = tokens(6, 13), tokens(6, 14)
    kw = dict(n_samples=300, pair_batch=3, row_batch=256, n_bootstrap=0, verbose=False, nte_fn=nte)
    a = cf_shapley.compute_monte_carlo(model, clean, corrupt, False, **kw)
    b = cf_shapley.compute_monte_carlo(model, clean, corrupt, False, draws="device", **kw)
    assert a["players"] == b["players"]
    assert (np.abs(a["phi"] - b["phi"]) <= 4 * np.hypot(a["se_mc"], b["se_mc"]) + 1e-9).all()
