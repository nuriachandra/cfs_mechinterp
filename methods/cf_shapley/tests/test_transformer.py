"""Tests of the network adaptation (cf_shapley.py) on tiny random HookedTransformers.

The paper has no transformer example, so these tests check that the network computation is the paper's
quantity: Eq. 5 by an independent patching implementation, Eq. 7 by enumerating orderings, Cor. A.18
(efficiency, null player) and D1 (admissibility) on a component that cannot affect the output.
"""
import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from methods.cf_shapley import cf_shapley  # noqa: E402
from methods.cf_shapley.shapley import shapley_by_permutations  # noqa: E402

KL = cf_shapley.kl_divergence      # the tiny test models are categorical; they need an explicit outcome


def tiny_model(d_vocab_out=-1, seed=0):
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=2, n_heads=2, d_model=8, d_head=4, d_mlp=16, d_vocab=6, d_vocab_out=d_vocab_out, n_ctx=5,
        act_fn="relu", use_attn_result=True, seed=seed, normalization_type=None)
    model = transformer_lens.HookedTransformer(cfg)
    model.eval()
    return model


def inputs(n, seed):
    g = t.Generator().manual_seed(seed)
    x = t.randint(1, 6, (n, 5), generator=g)
    x[:, 0] = 0  # BOS
    return x


@pytest.fixture(scope="module")
def run():
    t.manual_seed(0)
    model = tiny_model()
    clean, corrupt = inputs(12, 1), inputs(12, 2)
    return model, clean, corrupt, cf_shapley.compute(model, clean, corrupt, True, batch_size=5, nte_fn=KL,
                                                      n_bootstrap=50, verbose=False)


def independent_nte(model, players, x, x_corrupt, coalition):
    """Eq. 5 for one pair, written without CoalitionPatcher: clean output vs output with the coalition patched."""
    _, cache = model.run_with_cache(x_corrupt)
    hooks = []
    for label in coalition:
        _, name, head = next(p for p in players if p[0] == label)

        def hook(act, hook, name=name, head=head):
            act = act.clone()
            if head is None:
                act[:] = cache[name]
            else:
                act[:, :, head] = cache[name][:, :, head]
            return act
        hooks.append((name, hook))
    clean = model(x)
    patched = model.run_with_hooks(x, fwd_hooks=hooks)
    return float(cf_shapley.kl_divergence(patched, clean)[0])


def test_players(run):
    model, *_ = run
    assert [p[0] for p in cf_shapley.get_players(model)] == ["L0H0", "L0H1", "MLP0", "L1H0", "L1H1", "MLP1"]


def test_empty_coalition_and_nonnegative(run):
    """NTE(empty) = 0 (consistency); for classification the NTE is a KL divergence, so every NTE is >= 0."""
    *_, r = run
    assert r["v_mean"][0] == 0
    assert (r["v_mean"] >= -1e-7).all()


def test_eq5_matches_independent_patching(run):
    """Each coalition value equals an independently written resample-patching of Eq. 5, for one pair."""
    model, clean, corrupt, _ = run
    players = cf_shapley.get_players(model)
    with t.inference_mode():
        v = cf_shapley.coalition_values(model, players, clean[:1], corrupt[:1], True, KL)[0]
        for m in [1, 2, 5, 12, 33, 63]:
            coalition = [players[i][0] for i in range(len(players)) if m >> i & 1]
            assert v[m] == pytest.approx(independent_nte(model, players, clean[:1], corrupt[:1], coalition),
                                         abs=1e-5)


def test_eq7_by_orderings_matches_compute(run):
    """phi_pairs[0] equals Eq. 7 evaluated literally over all 6! orderings on that pair's value function."""
    model, clean, corrupt, r = run
    players = cf_shapley.get_players(model)
    labels = [p[0] for p in players]
    with t.inference_mode():
        v = cf_shapley.coalition_values(model, players, clean[:1], corrupt[:1], True, KL)[0]
    literal = shapley_by_permutations(lambda s: v[sum(1 << labels.index(p) for p in s)], labels)
    np.testing.assert_allclose(r["phi_pairs"][0], [literal[p] for p in labels], atol=1e-6)


def test_efficiency_per_pair_and_overall(run):
    """Cor. A.18: sum_X phi_X = v(X) - v(empty), per pair and for the averaged value function (Eq. 6)."""
    model, clean, corrupt, r = run
    assert r["phi"].sum() == pytest.approx(r["v_all"], rel=1e-6)
    with t.inference_mode():
        v = cf_shapley.coalition_values(model, cf_shapley.get_players(model), clean, corrupt, True, KL)
    # float32 forward passes batched differently (5 vs 12 rows) agree to ~1e-7
    np.testing.assert_allclose(r["phi_pairs"].sum(1), v[:, -1], atol=1e-6)
    assert np.isfinite(r["delta_var"]).all() and (r["delta_var"] >= 0).all()


def test_d1_dead_components_get_zero():
    """D1 / null player: a head whose W_O is zero and an MLP whose W_out is zero output a constant, so no
    coalition changes when they join: phi = 0 and Var[Delta] = 0 (Def. A.16)."""
    t.manual_seed(0)
    model = tiny_model(seed=3)
    with t.no_grad():
        model.blocks[0].attn.W_O[1].zero_()     # L0H1
        model.blocks[1].mlp.W_out.zero_()       # MLP1
    r = cf_shapley.compute(model, inputs(8, 4), inputs(8, 5), True, n_bootstrap=10, verbose=False, nte_fn=KL)
    i_head, i_mlp = r["players"].index("L0H1"), r["players"].index("MLP1")
    assert r["phi"][i_head] == pytest.approx(0, abs=1e-7) and r["phi"][i_mlp] == pytest.approx(0, abs=1e-7)
    assert r["delta_var"][i_head] == pytest.approx(0, abs=1e-10)
    assert abs(r["phi"]).max() > 1e-4      # the live components do get credit


def test_regression_output():
    """Regression models (d_vocab_out = 1): efficiency holds with signed NTEs, which may sum to about 0."""
    t.manual_seed(0)
    model = tiny_model(d_vocab_out=1, seed=7)
    r = cf_shapley.compute(model, inputs(6, 8), inputs(6, 9), False, n_bootstrap=10, verbose=False)
    assert r["phi"].sum() == pytest.approx(r["v_all"], rel=1e-6, abs=1e-9)


def test_regression_nte_is_signed_eq5_difference():
    """Regression NTE = f(x) - f_{Z(x')}(x), not a distance: checked for the full coalition against a run with
    every head and MLP patched from x' by plain hooks, and it is negative for some pairs."""
    t.manual_seed(0)
    model = tiny_model(d_vocab_out=1, seed=7)
    x, xc = inputs(16, 8), inputs(16, 9)
    players = cf_shapley.get_players(model)
    with t.inference_mode():
        v = cf_shapley.coalition_values(model, players, x, xc, False)
        names = {name for _, name, _ in players}
        _, cache = model.run_with_cache(xc, names_filter=lambda n: n in names)
        patched = model.run_with_hooks(x, fwd_hooks=[(n, lambda act, hook: cache[hook.name]) for n in names])
        expected = (model(x)[:, 1:, 0] - patched[:, 1:, 0]).mean(-1).cpu().double().numpy()
    np.testing.assert_allclose(v[:, -1], expected, atol=1e-5)
    assert (v < 0).any() and (v > 0).any()


# ---- Monte Carlo (compute_monte_carlo) ------------------------------------------------------------------

def test_row_masks_match_global_masks(run):
    """Check of 8.2: per-row-mask values equal CoalitionPatcher's global-mask values for random (pair, Z)."""
    model, clean, corrupt, _ = run
    players = cf_shapley.get_players(model)
    n = len(players)
    rng = np.random.default_rng(0)
    rows, ms = rng.integers(0, len(clean), 50), rng.integers(0, 2 ** n, 50)
    with t.inference_mode():
        exact = cf_shapley.coalition_values(model, players, clean, corrupt, True, KL)
        patcher = cf_shapley.RowPatcher(model, players, clean, corrupt, KL)
        masks = t.from_numpy(((ms[:, None] >> np.arange(n)) & 1).astype(bool))
        got = patcher.values(t.from_numpy(rows), masks).cpu().double().numpy()
    np.testing.assert_allclose(got, exact[rows, ms], atol=1e-6)




def test_monte_carlo_matches_exact(run):
    """compute_monte_carlo is unbiased for compute()'s phi on the same pairs: within 4 se_mc per component."""
    model, clean, corrupt, r = run
    s = cf_shapley.compute_monte_carlo(model, clean, corrupt, True, n_samples=200, nte_fn=KL,
                                       pair_batch=5, row_batch=97, n_bootstrap=20, verbose=False)
    assert s["players"] == r["players"]
    assert s["v_all"] == pytest.approx(r["v_all"], rel=1e-5)
    assert (np.abs(s["phi"] - r["phi"]) <= 4 * s["se_mc"] + 1e-6).all()
    assert (s["delta_var"] >= 0).all() and (s["se_tot"] > 0).all()


def test_monte_carlo_dead_components_get_zero():
    """D1 / null player: every sampled marginal of a dead head or MLP is 0, so phi = 0 and Var[Delta] = 0."""
    t.manual_seed(0)
    model = tiny_model(seed=3)
    with t.no_grad():
        model.blocks[0].attn.W_O[1].zero_()
        model.blocks[1].mlp.W_out.zero_()
    r = cf_shapley.compute_monte_carlo(model, inputs(8, 4), inputs(8, 5), True, n_samples=4, n_bootstrap=10, nte_fn=KL,
                                       verbose=False)
    for label in ("L0H1", "MLP1"):
        i = r["players"].index(label)
        assert r["phi"][i] == pytest.approx(0, abs=1e-7) and r["delta_var"][i] == pytest.approx(0, abs=1e-10)
    assert abs(r["phi"]).max() > 1e-4


def test_monte_carlo_regression_output():
    t.manual_seed(0)
    model = tiny_model(d_vocab_out=1, seed=7)
    r = cf_shapley.compute_monte_carlo(model, inputs(6, 8), inputs(6, 9), False, n_samples=4, n_bootstrap=10,
                                       verbose=False)
    assert np.isfinite(r["phi"]).all() and r["deltas"].shape == (6, 4, len(r["players"]))


def test_custom_nte_fn_gets_global_pair_index(run):
    """A custom NTE function is used by both compute and compute_monte_carlo, and receives each row's index in the
    full data (not within its batch): here it returns the default KL times (1 + pair index)."""
    model, clean, corrupt, r = run
    default = KL
    scaled = lambda patched, clean_out, pair_index: default(patched, clean_out, pair_index) * (1 + pair_index.to(patched.device))
    ex = cf_shapley.compute(model, clean, corrupt, True, batch_size=5, n_bootstrap=10, verbose=False, nte_fn=scaled)
    np.testing.assert_allclose(ex["phi_pairs"], r["phi_pairs"] * (1 + np.arange(len(clean)))[:, None], rtol=1e-4, atol=1e-7)
    mc = cf_shapley.compute_monte_carlo(model, clean, corrupt, True, n_samples=2, pair_batch=5, n_bootstrap=10,
                                        verbose=False, nte_fn=scaled)
    np.testing.assert_allclose(mc["v_all"], np.mean(ex["phi_pairs"].sum(1)), rtol=1e-4)


def test_categorical_needs_explicit_nte_fn():
    """No default outcome for categorical outputs; the default for single-value outputs is clean - patched."""
    with pytest.raises(ValueError):
        cf_shapley.default_nte_fn(True)
    assert cf_shapley.default_nte_fn(False) is cf_shapley.output_difference


def test_logit_diff_nte_fn(run):
    """logit_diff_nte_fn: 0 for no patching; otherwise LD(clean) - LD(patched) with each pair's own tokens."""
    model, clean, corrupt, _ = run
    g = t.Generator().manual_seed(3)
    correct, wrong = t.randint(0, 6, (len(clean),), generator=g), t.randint(0, 6, (len(clean),), generator=g)
    nte_fn = cf_shapley.logit_diff_nte_fn(correct, wrong)
    with t.inference_mode():
        out_clean, out_corrupt = model(clean), model(corrupt)
        rows = t.arange(len(clean))
        assert nte_fn(out_clean, out_clean, rows).abs().max() == 0
        got = nte_fn(out_corrupt, out_clean, rows)
        last_c, last_x = out_clean[:, -1], out_corrupt[:, -1]
        expected = (last_c[rows, correct] - last_c[rows, wrong]) - (last_x[rows, correct] - last_x[rows, wrong])
        np.testing.assert_allclose(got.cpu().numpy(), expected.cpu().numpy(), atol=1e-6)
        assert t.equal(nte_fn(out_corrupt[3:5], out_clean[3:5], rows[3:5]), got[3:5])   # uses pair_index, not row
