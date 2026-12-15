"""Tests of Edge Attribution Patching (methods/eap/eap.py), on tiny random models in float64 and on GPT-2 small.

The main check (test_first_order_taylor) patches one edge a small step towards its corrupted value with an
independent implementation and compares the measured slope with the EAP score, for edges of every kind.
"""
import os
import sys

import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from methods.eap import eap  # noqa: E402

TOK_A, TOK_B = 2, 5        # the metric: logit of token A minus logit of token B at the last position


def tiny(normalization="LN", attn_only=False, seed=0, act_fn="gelu"):
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=2, n_heads=2, d_model=8, d_head=4, d_mlp=None if attn_only else 16, d_vocab=7, n_ctx=6,
        act_fn=None if attn_only else act_fn, attn_only=attn_only, normalization_type=normalization, seed=seed,
        dtype=t.float64, device="cpu")
    model = transformer_lens.HookedTransformer(cfg)
    model.eval()
    return model


def tokens(n, seed):
    g = t.Generator().manual_seed(seed)
    return t.randint(0, 7, (n, 6), generator=g)


def metric(logits, pair_index=None):
    return logits[:, -1, TOK_A] - logits[:, -1, TOK_B]


def scores_of(model, clean, corrupt, **kw):
    r = eap.edge_attribution_scores(model, clean, corrupt, metric, **kw)
    return dict(zip([e[:4] for e in r["edges"]], r["scores"])), r


def patched_metric(model, clean, corrupt, edge, eps):
    """Mean metric on `clean` with only `edge` moved eps of the way to its corrupted value (independent of eap.py)."""
    with eap._graph_hooks_on(model):
        _, cache = model.run_with_cache(corrupt)
        clean_cache = {}
        head = edge.receiver_index[2] if len(edge.receiver_index) == 3 else None
        s_head = edge.sender_index[2] if len(edge.sender_index) == 3 else None

        def remember(act, hook):
            clean_cache[hook.name] = act.detach().clone()

        def nudge(act, hook):
            if edge.kind == "internal":                       # the head's own q (or k, v)
                delta = cache[edge.receiver][:, :, head] - act[:, :, head]
            else:                                             # the sender's output, added into this input only
                c = cache[edge.sender] if s_head is None else cache[edge.sender][:, :, s_head]
                v = clean_cache[edge.sender] if s_head is None else clean_cache[edge.sender][:, :, s_head]
                delta = c - v
            act = act.clone()
            if head is None:
                act += eps * delta
            else:
                act[:, :, head] += eps * delta
            return act

        hooks = [(edge.receiver, nudge)]
        if edge.kind == "addition":
            hooks.insert(0, (edge.sender, remember))
        with t.no_grad():
            return float(metric(model.run_with_hooks(clean, fwd_hooks=hooks)).mean())


# ---- the edge set ---------------------------------------------------------------------------------------

def acdc_edges(model):
    from acdc.TLACDCCorrespondence import TLACDCCorrespondence
    from acdc.TLACDCEdge import EdgeType
    with eap._graph_hooks_on(model):
        corr = TLACDCCorrespondence.setup_from_model(model)
    kinds = {EdgeType.ADDITION.value: "addition", EdgeType.DIRECT_COMPUTATION.value: "internal"}
    return {(c, ci.hashable_tuple, p, pi.hashable_tuple): kinds[e.edge_type.value]
            for (c, ci, p, pi), e in corr.edge_dict().items() if e.edge_type.value != EdgeType.PLACEHOLDER.value}


@pytest.mark.parametrize("attn_only", [False, True])
def test_edge_set_equals_acdcs_tiny(attn_only):
    pytest.importorskip("acdc")
    model = tiny(attn_only=attn_only)
    ours = {e[:4]: e.kind for e in eap.edge_list(model)}
    assert len(ours) == len(eap.edge_list(model))                       # no duplicates
    assert ours == acdc_edges(model)


def test_edge_set_equals_acdcs_gpt2_small():
    """32,923 edges: 32,491 into inputs plus 432 internal q/k/v edges, as in ACDC's graph of GPT-2 small."""
    pytest.importorskip("acdc")
    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cpu")
    ours = {e[:4]: e.kind for e in eap.edge_list(model)}
    assert len(ours) == 32923 and sum(k == "internal" for k in ours.values()) == 432
    assert ours == acdc_edges(model)


# ---- correctness of the scores ------------------------------------------------------------------------

@pytest.mark.parametrize("normalization", ["LN", None])
def test_first_order_taylor(normalization):
    """For edges of every kind, d/d(eps) of the metric when only that edge moves eps towards its corrupted value,
    at eps = 0, equals the EAP score (Eq. 2). Central differences in float64."""
    model = tiny(normalization)
    clean, corrupt = tokens(5, 1), tokens(5, 2)
    scores, r = scores_of(model, clean, corrupt)
    rng = np.random.default_rng(0)
    edges = r["edges"]
    groups = {}
    for e in edges:                                                      # one group per (kind, receiver type)
        groups.setdefault((e.kind, e.receiver.split(".")[-1], e.sender.split(".")[-1]), []).append(e)
    checked = 0
    for group in groups.values():
        for i in rng.choice(len(group), size=min(3, len(group)), replace=False):
            e, eps = group[i], 1e-4
            slope = (patched_metric(model, clean, corrupt, e, eps) - patched_metric(model, clean, corrupt, e, -eps)) / (2 * eps)
            assert slope == pytest.approx(scores[e[:4]], rel=1e-5, abs=1e-9), e
            checked += 1
    assert checked >= 10


def test_exact_where_metric_is_linear():
    """Without LayerNorm the metric is linear in the final residual stream, so for edges into it the EAP score
    equals full activation patching of the edge (Eq. 1), not just its first-order estimate."""
    model = tiny(normalization=None)
    clean, corrupt = tokens(5, 3), tokens(5, 4)
    scores, r = scores_of(model, clean, corrupt)
    base = patched_metric(model, clean, corrupt, r["edges"][0], 0.0)
    for e in r["edges"]:
        if e.receiver.endswith("hook_resid_post"):
            assert patched_metric(model, clean, corrupt, e, 1.0) - base == pytest.approx(scores[e[:4]], abs=1e-10)


def test_null_edges():
    model = tiny(seed=3)
    with t.no_grad():
        model.blocks[0].attn.W_O[1].zero_()                              # head L0H1 writes nothing
        model.blocks[1].attn.W_Q[0].zero_()
        model.blocks[1].attn.b_Q[0].zero_()                              # head L1H0's query is always 0
    clean, corrupt = tokens(4, 5), tokens(4, 6)
    scores, _ = scores_of(model, clean, corrupt)
    out_of_dead = [v for k, v in scores.items() if k[2:] == ("blocks.0.attn.hook_result", (None, None, 1))]
    assert len(out_of_dead) > 0 and np.allclose(out_of_dead, 0, atol=1e-12)
    assert scores[("blocks.1.attn.hook_q", (None, None, 0), "blocks.1.hook_q_input", (None, None, 0))] == pytest.approx(0, abs=1e-12)
    assert max(abs(v) for v in scores.values()) > 1e-4
    same, _ = scores_of(model, clean, clean)
    assert np.allclose(list(same.values()), 0, atol=1e-12)


def test_batch_invariance_and_restores_model_settings():
    model = tiny(seed=4)
    clean, corrupt = tokens(7, 7), tokens(7, 8)
    before = (model.cfg.use_attn_result, model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in)
    one, r = scores_of(model, clean, corrupt)
    split, _ = scores_of(model, clean, corrupt, batch_size=3)
    np.testing.assert_allclose(list(one.values()), [split[k] for k in one], rtol=1e-10, atol=1e-13)
    assert (model.cfg.use_attn_result, model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in) == before
    assert r["n_forward"] == 2 and r["n_backward"] == 1


def test_top_k_and_entry_ranks():
    edges = [eap.Edge(f"r{i}", (None,), "s", (None,), "addition") for i in range(4)]
    scores = [0.1, -0.5, 0.3, 0.0]
    assert [e.receiver for e in eap.top_k(edges, scores, 2)] == ["r1", "r2"]
    ranks = eap.entry_ranks(edges, scores, lambda e: [e.receiver[-1], "all"])
    assert ranks == {"1": 1, "2": 2, "0": 3, "3": 4, "all": 1}


# ---- agreement with the authors' implementation -------------------------------------------------------

def test_matches_authors_code():
    """Same scores as Syed et al.'s acdc_nodes(mode="edge") (github.com/Aaquib111/edge-attribution-patching at
    7124ef8), up to their sign (clean - corrupt) and their use of the batch-mean metric (we report the mean over
    pairs, which is the same number). Set EAP_AUTHORS_REPO to a checkout to run this test."""
    repo = os.environ.get("EAP_AUTHORS_REPO")
    if not repo or not os.path.isdir(repo):
        pytest.skip("EAP_AUTHORS_REPO not set")
    pytest.importorskip("acdc")
    sys.path.insert(0, repo)
    from utils.prune_utils import acdc_nodes  # the authors' code
    from acdc.TLACDCExperiment import TLACDCExperiment
    import acdc.TLACDCExperiment as acdc_experiment
    acdc_experiment.show = lambda *a, **k: None

    model = tiny(seed=5)
    clean, corrupt = tokens(6, 9), tokens(6, 10)
    ours, _ = scores_of(model, clean, corrupt)
    with eap._graph_hooks_on(model):
        mean_metric = lambda logits: metric(logits).mean()
        exp = TLACDCExperiment(model=model, threshold=0.0, using_wandb=False, zero_ablation=False, ds=clean,
                               ref_ds=corrupt, metric=mean_metric, verbose=False, online_cache_cpu=False,
                               corrupted_cache_cpu=False, images_output_dir="/tmp", add_sender_hooks=True,
                               add_receiver_hooks=False)
        # Their code was written for an ACDC version where corr.nodes() returns the node list.
        node_list = exp.corr.nodes_list()
        exp.corr.nodes = lambda: node_list
        theirs = acdc_nodes(model, clean, corrupt, mean_metric, threshold=-np.inf, exp=exp, attr_absolute_val=False,
                            mode="edge")
    theirs = {(d.hook_point_name, d.index.hashable_tuple, p.hook_point_name, p.index.hashable_tuple): v
              for (p, d), v in theirs.items()}
    # Their rule for skipping backward edges drops two kinds of real edges of ACDC's graph: embedding
    # (blocks.0.hook_resid_pre, read as "layer 0") -> layer-0 q/k/v inputs, and last MLP -> final residual stream
    # (same layer). Their code predates the current node names; we keep these edges.
    last = model.cfg.n_layers - 1
    expected_missing = {k for k in ours if (k[2] == "blocks.0.hook_resid_pre" and k[0].startswith("blocks.0.hook_")
                                            and k[0].endswith(("q_input", "k_input", "v_input")))
                        or k == (f"blocks.{last}.hook_resid_post", (None,), f"blocks.{last}.hook_mlp_out", (None,))}
    assert set(theirs) <= set(ours)
    assert set(ours) - set(theirs) == expected_missing
    for k, v in theirs.items():
        assert -v == pytest.approx(ours[k], rel=1e-6, abs=1e-10), k
