"""Tests of the IOI / GPT-2 small adapter: ACDC's data and Wang et al.'s circuit, and the logit-difference NTE."""
import numpy as np
import pytest
import torch as t

from benchmarks.ioi_gpt2_small import ioi_gpt2_small as ioi
from acdc.ioi.utils import IOI_CIRCUIT
from methods.cf_shapley import cf_shapley


@pytest.fixture(scope="module")
def model():
    return ioi.load_model("cpu")


@pytest.fixture(scope="module")
def data():
    return ioi.get_data("validation")


def test_ground_truth_is_wangs_26_heads():
    gt = ioi.ground_truth_heads()
    assert len(gt) == 26 and len(ioi.GROUND_TRUTH) == 7
    assert {"L9H9", "L10H0", "L9H6", "L10H7", "L11H10", "L2H2", "L4H11"} <= gt


def test_data_matches_acdc(data):
    """100 prompts of 15 tokens, from one template; the corrupted prompt keeps the template but changes names."""
    assert data.clean.shape == data.corrupt.shape == (100, 15)
    assert (data.io != data.s).all()
    assert (data.clean[:, -1] == data.clean[0, -1]).all()            # every prompt ends with the same token, " to"
    assert not t.equal(data.clean, data.corrupt)
    test = ioi.get_data("test")
    assert not t.equal(test.clean, data.clean)


def test_model_solves_ioi(model, data):
    """GPT-2 small prefers IO over S on clean prompts; the corrupted prompts remove that preference."""
    with t.inference_mode():
        ld_clean = cf_shapley.logit_diff(model(data.clean), data.io, data.s)
        ld_corrupt = cf_shapley.logit_diff(model(data.corrupt), data.io, data.s)
    assert ld_clean.mean() > 2 and (ld_clean > 0).float().mean() > 0.9
    assert abs(ld_corrupt.mean()) < 1


def test_logit_diff_nte(model, data):
    """NTE of no components is 0; NTE of every component equals LD(clean) - LD(run with all heads and MLPs patched),
    computed with plain hooks; pair_index selects each prompt's own IO and S."""
    x, xc, io, s = data.clean[:4], data.corrupt[:4], data.io[:4], data.s[:4]
    players = cf_shapley.get_players(model)
    nte_fn = cf_shapley.logit_diff_nte_fn(io, s)
    with t.inference_mode():
        patcher = cf_shapley.RowPatcher(model, players, x, xc, nte_fn)
        n = len(players)
        empty = patcher.values(t.arange(4), t.zeros(4, n, dtype=t.bool))
        full = patcher.values(t.arange(4), t.ones(4, n, dtype=t.bool))
        names = {name for _, name, _ in players}
        _, cache = model.run_with_cache(xc, names_filter=lambda nm: nm in names)
        patched = model.run_with_hooks(x, fwd_hooks=[(nm, lambda act, hook: cache[hook.name]) for nm in names])
        expected = cf_shapley.logit_diff(model(x), io, s) - cf_shapley.logit_diff(patched, io, s)
    assert empty.abs().max() < 1e-4
    np.testing.assert_allclose(full.numpy(), expected.numpy(), atol=1e-3)


def test_qkv_ground_truth(model):
    """74 head inputs: every q, k, v of the 26 circuit heads except the 4 induction heads' queries."""
    gt = ioi.qkv_ground_truth(model)
    induction = set(ioi.GROUND_TRUTH["induction"])
    expected = {f"{h}.{c}" for h in ioi.ground_truth_heads() for c in "qkv"} - {f"{h}.q" for h in induction}
    assert gt == expected and len(gt) == 74


def test_circuit_evaluator(model, data):
    """Keeping everything gives the full model (KL 0); a whole head equals its three inputs; keeping nothing equals
    patching every head input and MLP from the corrupt prompt."""
    from benchmarks.ioi_gpt2_small.faithfulness import CircuitEvaluator
    x, xc, io, s = data.clean[:6], data.corrupt[:6], data.io[:6], data.s[:6]
    ev = CircuitEvaluator(model, x, xc, io, s)
    everything = ev.evaluate(set(ev.labels))
    assert everything["logit_diff"] == pytest.approx(float(ev.full_ld.mean()), abs=1e-4)
    assert everything["kl"] == pytest.approx(0, abs=1e-5)
    whole, split = ev.evaluate({"L9H9", "MLP0"}), ev.evaluate({"L9H9.q", "L9H9.k", "L9H9.v", "MLP0"})
    assert (whole["logit_diff"], whole["kl"], whole["n_kept"]) == (split["logit_diff"], split["kl"], split["n_kept"])
    nothing = ev.evaluate(set())
    players = cf_shapley.get_qkv_players(model)
    with t.inference_mode():
        names = {name for _, name, _ in players}
        _, cache = model.run_with_cache(xc, names_filter=lambda nm: nm in names)
        patched = model.run_with_hooks(x, fwd_hooks=[(nm, lambda act, hook: cache[hook.name]) for nm in names])
    assert nothing["logit_diff"] == pytest.approx(float(cf_shapley.logit_diff(patched, io, s).mean()), abs=1e-3)
    with pytest.raises(AssertionError):
        ev.evaluate({"L12H0"})


def test_component_helpers_and_acdc_auc():
    from evaluation.components import component_of, head_input_of
    from evaluation.metrics import ranking_roc_points, roc_auc_acdc_style
    assert head_input_of("blocks.5.hook_q_input[5]") == "L5H5.q" and component_of("blocks.5.hook_q_input[5]") == "L5H5"
    assert head_input_of("blocks.5.attn.hook_result[5]") is None
    assert roc_auc_acdc_style(*ranking_roc_points([3, 2, 1, 0], [1, 1, 0, 0]))[0] == 1.0
    # Released ACDC points reproduce the published node AUCs (Table 2: 0.777 logit difference, 0.880 KL).
    import json
    import os
    here = os.path.join(os.path.dirname(__file__), "..", "acdc_released")
    for metric, expected in (("logit_diff", 0.777), ("kl_div", 0.880)):
        r = json.load(open(os.path.join(here, f"acdc-ioi-{metric}-False-0.json")))
        r = r["trained"]["random_ablation"]["ioi"][metric]["ACDC"]
        pts = [(x, y) for x, y in zip(r["node_fpr"], r["node_tpr"]) if np.isfinite(x) and np.isfinite(y)]
        assert roc_auc_acdc_style(*zip(*pts))[0] == pytest.approx(expected, abs=5e-4)


def test_eap_on_ioi_matches_paper_fig10(model, data):
    """EAP on GPT-2 small IOI (Syed et al. 2023, App. E / Fig. 10): edges out of the name mover heads have mostly
    negative scores ("ablating these edges removes the model's ability to output the indirect object, lowering the
    logit difference") and edges out of the negative name movers mostly positive ("ablating these edges improves the
    logit difference"). Edge roles are those of the sending head; edges of Wang et al.'s circuit as encoded by ACDC.
    Also a loose check that EAP recovers ACDC's ground-truth edges well (the paper reports AUC 0.904 on its data)."""
    from acdc.ioi.utils import get_ioi_true_edges
    from benchmarks.ioi_gpt2_small.run_eap import logit_diff_metric
    from evaluation.metrics import ranking_roc_points, roc_auc_acdc_style
    from methods.eap import eap
    r = eap.edge_attribution_scores(model, data.clean, data.corrupt, logit_diff_metric(data.io, data.s), batch_size=25)
    keys = [e[:4] for e in r["edges"]]
    gt = set(get_ioi_true_edges(model)) & set(keys)
    assert len(gt) == 1041

    def role_mean(role):
        heads = {(f"blocks.{l}.attn.hook_result", (None, None, h)) for l, h in IOI_CIRCUIT[role]}
        return np.mean([s for k, s in zip(keys, r["scores"]) if k in gt and k[2:] in heads])

    assert role_mean("name mover") < 0 < role_mean("negative")
    auc = roc_auc_acdc_style(*ranking_roc_points(np.abs(r["scores"]), [k in gt for k in keys]))[0]
    assert auc > 0.8, auc


# ---- EAP-IG on IOI (slow: 5 + 50 blended forward/backward passes per batch, about 3 min on a CPU) -----------

@pytest.fixture(scope="module")
def eap_ig_scores(model, data):
    """EAP-IG scores (logit difference) at m = 5 and m = 50, batches of 25 pairs."""
    from benchmarks.ioi_gpt2_small.run_eap import logit_diff_metric
    from methods.eap import eap
    metric = logit_diff_metric(data.io, data.s)
    return {m: eap.edge_attribution_scores(model, data.clean, data.corrupt, metric, batch_size=25, ig_steps=m)
            for m in (5, 50)}


def test_eap_ig_completeness_on_ioi(model, data, eap_ig_scores):
    """At m = 50 the scores of all edges out of the embedding sum to the mean L(x') - L(x) within 3% (observed 0.16%;
    vs -4.02 the sum is +2.42 at m = 1, i.e. EAP, 9.6% off at m = 5, 0.25% at m = 10).

    Hanna et al. 2024, Sec. 3, p. 4: "IG resolves this issue by cumulating the gradients along the straight-line path
    from s′ to s." App. C, p. 16: "Sundararajan et al. (2017) recommends between 20 and 300 to approximate the
    integral within 5%."
    """
    r = eap_ig_scores[50]
    total = sum(s for e, s in zip(r["edges"], r["scores"]) if e.sender == "blocks.0.hook_resid_pre")
    with t.inference_mode():
        delta = float((cf_shapley.logit_diff(model(data.corrupt), data.io, data.s)
                       - cf_shapley.logit_diff(model(data.clean), data.io, data.s)).mean())
    assert delta < -3
    assert abs(total - delta) <= 0.03 * abs(delta), (total, delta)


def test_eap_ig_converges_on_ioi(eap_ig_scores):
    """m = 5 ranks the edges almost as m = 50 does: Spearman over all 32,923 signed scores >= 0.98 and >= 95% of the
    top 200 by |score| shared. Thresholds frozen from one calibration run (CPU, batch 25): Spearman 0.991, overlap
    0.975 (m = 1, i.e. EAP: 0.835, 0.76; m = 2: 0.970, 0.94; m = 10: 0.998, 0.99).

    Hanna et al. 2024, App. C, p. 16: "Our results (Figure 7) indicate that few steps are needed to attain high
    faithfulness." "All circuits found with m > 2 have similar, high, faithfulness across tasks."
    """
    from scipy.stats import spearmanr
    s5, s50 = eap_ig_scores[5]["scores"], eap_ig_scores[50]["scores"]
    assert spearmanr(s5, s50).correlation >= 0.98
    top = lambda s: set(np.argsort(-np.abs(s))[:200])
    assert len(top(s5) & top(s50)) >= 0.95 * 200
