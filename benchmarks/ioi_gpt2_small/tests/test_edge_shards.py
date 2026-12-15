"""Tests of how run_cf_shapley_edges.py saves and combines shards of prompt pairs."""
import json

import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from benchmarks.ioi_gpt2_small.run_cf_shapley_edges import check_shards, merge_shards, shard_summary  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402

SETTINGS = {"game": "full", "n_samples": 6, "seed": 0, "top_heads": None, "n_players": 3, "players_sha1": "x"}


def make_shards(deltas, cuts, settings=SETTINGS):
    """Shards of the pairs of deltas (pairs, samples, players), split at `cuts`, as run_shards saves them."""
    bounds = [0] + list(cuts) + [len(deltas)]
    return [{"first_pair": lo, "last_pair": hi, "settings": json.dumps(settings), **shard_summary(deltas[lo:hi])}
            for lo, hi in zip(bounds, bounds[1:])]


def test_merge_equals_compute_monte_carlo():
    """Merging shards cut from compute_monte_carlo's sampled marginals gives exactly its phi, se_tot, se_mc and
    delta_var, whatever the cut points and shard order."""
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=1, n_heads=1, d_model=8, d_head=4, d_vocab=7, n_ctx=6, attn_only=True, normalization_type="LN",
        seed=0, dtype=t.float64, device="cpu")
    model = transformer_lens.HookedTransformer(cfg)
    model.eval()
    g = t.Generator().manual_seed(0)
    clean, corrupt = t.randint(0, 7, (9, 6), generator=g), t.randint(0, 7, (9, 6), generator=g)
    nte = lambda patched, c, i: (c[:, -1, 2] - c[:, -1, 5]) - (patched[:, -1, 2] - patched[:, -1, 5])
    r = cf_shapley.compute_monte_carlo(model, clean, corrupt, False, n_samples=6, row_batch=64, n_bootstrap=0,
                                       verbose=False, nte_fn=nte, players=cf_shapley.get_edge_players(model),
                                       patcher_cls=cf_shapley.EdgeRowPatcher)
    for cuts in ([4], [1, 2, 7], [3, 5]):
        shards = make_shards(r["deltas"], cuts)
        merged = merge_shards(shards[::-1], 6)                      # order on disk must not matter
        np.testing.assert_allclose(merged["phi"], r["phi"], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(merged["phi_pairs"], r["phi_pairs"], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(merged["se_tot"], r["se_tot"], rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(merged["se_mc"], r["se_mc"], rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(merged["delta_var"], r["delta_var"], rtol=1e-10, atol=1e-15)


def test_checks_accept_a_complete_set():
    shards = make_shards(np.random.default_rng(0).normal(size=(10, 6, 3)), [3, 7])
    check_shards(shards, SETTINGS, 0, 10)


def test_checks_refuse_missing_pairs():
    shards = make_shards(np.random.default_rng(0).normal(size=(10, 6, 3)), [3, 7])
    with pytest.raises(AssertionError, match="expected pairs 0:10"):
        check_shards(shards[:2], SETTINGS, 0, 10)                     # pairs 7-9 missing
    with pytest.raises(AssertionError, match="expected pairs 0:12"):
        check_shards(shards, SETTINGS, 0, 12)                         # range asks for more pairs than were run


def test_checks_refuse_a_pair_in_two_shards():
    d = np.random.default_rng(0).normal(size=(10, 6, 3))
    shards = make_shards(d, [5]) + make_shards(d[4:6], [])            # pairs 4-5 again, as a separate shard
    shards[-1]["first_pair"], shards[-1]["last_pair"] = 4, 6
    with pytest.raises(AssertionError, match="more than one shard"):
        check_shards(shards, SETTINGS, 0, 10)


def test_checks_refuse_mixed_settings():
    d = np.random.default_rng(0).normal(size=(10, 6, 3))
    other = dict(SETTINGS, seed=1)
    shards = make_shards(d[:5], []) + [dict(make_shards(d[5:], [], other)[0], first_pair=5, last_pair=10)]
    with pytest.raises(AssertionError, match="different settings"):
        check_shards(shards, SETTINGS, 0, 10)
