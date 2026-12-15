"""Tests of the q/k/v-split players (get_qkv_players): each head's query, key and value as separate components."""
import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from methods.cf_shapley import cf_shapley  # noqa: E402

KL = cf_shapley.kl_divergence


def model_with(n_heads, seed=0, split_qkv_input=False):
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=2, n_heads=n_heads, d_model=8, d_head=4, d_mlp=16, d_vocab=6, n_ctx=5, act_fn="relu",
        use_attn_result=True, use_split_qkv_input=split_qkv_input, seed=seed, normalization_type="LN")
    model = transformer_lens.HookedTransformer(cfg)
    model.eval()
    return model


def inputs(n, seed):
    g = t.Generator().manual_seed(seed)
    x = t.randint(1, 6, (n, 5), generator=g)
    x[:, 0] = 0
    return x


def random_masks(n, k, seed):
    return t.from_numpy(np.random.default_rng(seed).random((k, n)) < 0.5)


def test_labels_and_order():
    model = model_with(2)
    labels = [p[0] for p in cf_shapley.get_qkv_players(model)]
    assert labels[:7] == ["L0H0.q", "L0H0.k", "L0H0.v", "L0H1.q", "L0H1.k", "L0H1.v", "MLP0"]
    assert len(labels) == 2 * (2 * 3 + 1)
    assert [p[0] for p in cf_shapley.get_players(model)] == ["L0H0", "L0H1", "MLP0", "L1H0", "L1H1", "MLP1"]


def test_patching_q_equals_patching_the_heads_query_input():
    """Fixing attn.hook_q[h] at its x' value has the same effect as fixing head h's own copy of the residual
    stream that feeds its query (hook_q_input[h], split inputs on). Same for k and v."""
    model = model_with(2, seed=1, split_qkv_input=True)
    x, xc = inputs(6, 1), inputs(6, 2)
    players = cf_shapley.get_qkv_players(model)
    input_players = [(lab, f"blocks.{lab[1]}.hook_{lab[-1]}_input", h) if h is not None else (lab, name, h)
                     for lab, name, h in players]
    masks, rows = random_masks(len(players), 30, 0), t.from_numpy(np.random.default_rng(1).integers(0, 6, 30))
    with t.inference_mode():
        got = cf_shapley.RowPatcher(model, players, x, xc, KL).values(rows, masks)
        literal = cf_shapley.RowPatcher(model, input_players, x, xc, KL).values(rows, masks)
    np.testing.assert_allclose(got.cpu().numpy(), literal.cpu().numpy(), atol=1e-6)


def test_head_game_is_a_coarsening():
    """Patching a head's q, k and v together equals patching its output: v_head(Z) = v_qkv(Z with each head
    expanded to its q, k, v)."""
    model = model_with(2, seed=2)
    x, xc = inputs(6, 3), inputs(6, 4)
    heads, qkv = cf_shapley.get_players(model), cf_shapley.get_qkv_players(model)
    head_masks = random_masks(len(heads), 30, 2)
    expand = t.tensor([[lab.split(".")[0] == h for h in [p[0] for p in heads]] for lab, _, _ in qkv])
    qkv_masks = (head_masks.float() @ expand.float().T) > 0
    rows = t.from_numpy(np.random.default_rng(3).integers(0, 6, 30))
    with t.inference_mode():
        v_head = cf_shapley.RowPatcher(model, heads, x, xc, KL).values(rows, head_masks)
        v_qkv = cf_shapley.RowPatcher(model, qkv, x, xc, KL).values(rows, qkv_masks)
    np.testing.assert_allclose(v_head.cpu().numpy(), v_qkv.cpu().numpy(), atol=1e-6)


def test_full_patch_reproduces_corrupt_output():
    """Patching every q, k, v, MLP and the embeddings reproduces model(x') (all of V set to its x' values)."""
    model = model_with(2, seed=3)
    x, xc = inputs(4, 5), inputs(4, 6)
    names = sorted({name for _, name, _ in cf_shapley.get_qkv_players(model)})
    with t.inference_mode():
        _, cache = model.run_with_cache(xc)
        cf_shapley.check_full_patch(model, names, {n: cache[n] for n in names}, x, xc)


def test_null_query_and_key():
    """With W_Q = b_Q = 0 for head L0H0, its attention is uniform whatever q and k are: phi_q = phi_k = 0 and
    Var[Delta] = 0 exactly, while its values still matter."""
    t.manual_seed(0)
    model = model_with(1, seed=4)
    with t.no_grad():
        model.blocks[0].attn.W_Q.zero_()
        model.blocks[0].attn.b_Q.zero_()
    players = cf_shapley.get_qkv_players(model)
    r = cf_shapley.compute(model, inputs(8, 7), inputs(8, 8), True, nte_fn=KL, players=players, n_bootstrap=10,
                           verbose=False)
    assert r["players"] == [p[0] for p in players]
    for label in ("L0H0.q", "L0H0.k"):
        i = r["players"].index(label)
        assert r["phi"][i] == pytest.approx(0, abs=1e-7) and r["delta_var"][i] == pytest.approx(0, abs=1e-10)
    assert abs(r["phi"][r["players"].index("L0H0.v")]) > 1e-4


def test_monte_carlo_matches_exact_with_qkv_players():
    """compute_monte_carlo with q/k/v players is unbiased for compute()'s phi: within 4 se_mc per component."""
    t.manual_seed(0)
    model = model_with(1, seed=5)
    players = cf_shapley.get_qkv_players(model)
    clean, corrupt = inputs(10, 9), inputs(10, 10)
    ex = cf_shapley.compute(model, clean, corrupt, True, nte_fn=KL, players=players, n_bootstrap=10, verbose=False)
    mc = cf_shapley.compute_monte_carlo(model, clean, corrupt, True, n_samples=200, nte_fn=KL, players=players,
                                        pair_batch=5, row_batch=97, n_bootstrap=10, verbose=False)
    assert mc["players"] == ex["players"]
    assert mc["v_all"] == pytest.approx(ex["v_all"], rel=1e-5)
    assert (np.abs(mc["phi"] - ex["phi"]) <= 4 * mc["se_mc"] + 1e-6).all()
