"""Tests of EAP-IG (Hanna, Pezzelle & Belinkov 2024, arXiv 2403.17806): edge_attribution_scores(..., ig_steps=m) in
methods/eap/eap.py, on tiny random or hand-set models in float64 on the CPU, plus one check on GPT-2 small.

Quotes are verbatim from the paper (v2). Our score uses k = 1..m, as the paper's Eq. 3.
"""
import numpy as np
import pytest
import torch as t

transformer_lens = pytest.importorskip("transformer_lens")

from methods.eap import eap  # noqa: E402

TOK_A, TOK_B = 2, 5        # the metric: logit of token A minus logit of token B at the last position
VOCAB = 20
EMBED = "blocks.0.hook_resid_pre"
VARIANTS = [("LN", False), (None, False), ("LN", True), (None, True)]     # (normalization, attention only)


def tiny(normalization="LN", attn_only=False, seed=0, act_fn="gelu", n_layers=2):
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=n_layers, n_heads=2, d_model=8, d_head=4, d_mlp=None if attn_only else 16, d_vocab=VOCAB, n_ctx=6,
        act_fn=None if attn_only else act_fn, attn_only=attn_only, normalization_type=normalization, seed=seed,
        dtype=t.float64, device="cpu")
    model = transformer_lens.HookedTransformer(cfg)
    model.eval()
    return model


def tokens(n, seed, length=6):
    g = t.Generator().manual_seed(seed)
    return t.randint(0, VOCAB, (n, length), generator=g)


def metric(logits, pair_index=None):
    return logits[:, -1, TOK_A] - logits[:, -1, TOK_B]


def scores_of(model, clean, corrupt, metric_fn=metric, **kw):
    r = eap.edge_attribution_scores(model, clean, corrupt, metric_fn, **kw)
    return dict(zip([e[:4] for e in r["edges"]], r["scores"])), r


def head_part(act, index):
    """The slice of an activation that a node index refers to: one head's, or all of it."""
    return act[:, :, index[2]] if len(index) == 3 else act


def reference_ig(model, clean, corrupt, metric_fn, alphas):
    """Eq. 3 written out directly, independent of eap.py's scoring code.

    For each blend weight a in `alphas`, run the clean prompt with the embedding replaced by z' + a (z - z') and a
    zero tensor added at every receiving input (and at every q/k/v); autograd gives dL/d(that tensor), the gradient
    at the receiver. Average over the weights, then dot with the sender's corrupted-minus-clean output from plain
    runs and average over pairs. Returns ({edge: score}, {receiver: averaged gradient})."""
    edges = eap.edge_list(model)
    rows = t.arange(len(clean))
    with eap._graph_hooks_on(model):
        names = sorted({e.receiver for e in edges})
        with t.no_grad():
            _, act = model.run_with_cache(clean)
            _, act_c = model.run_with_cache(corrupt)
        z, z_c = act[EMBED], act_c[EMBED]
        grad = {n: t.zeros_like(act[n]) for n in names}
        for a in alphas:
            blend = z_c + a * (z - z_c)
            delta = {n: t.zeros_like(act[n], requires_grad=True) for n in names}
            hooks = [(EMBED, lambda x, hook: blend)] + [(n, lambda x, hook: x + delta[hook.name]) for n in names]
            loss = metric_fn(model.run_with_hooks(clean, fwd_hooks=hooks), rows).sum()
            for n, g in zip(names, t.autograd.grad(loss, [delta[n] for n in names])):
                grad[n] += g / len(alphas)
    scores = {}
    for e in edges:
        # An internal edge's difference is that of the head's q (or k, v) itself; an addition edge's is the sender's.
        src = e.receiver if e.kind == "internal" else e.sender
        idx = e.receiver_index if e.kind == "internal" else e.sender_index
        diff = head_part(act_c[src], idx) - head_part(act[src], idx)
        scores[e[:4]] = float((diff * head_part(grad[e.receiver], e.receiver_index)).sum()) / len(clean)
    return scores, grad


def right_sum(m):
    """Blend weights k/m, k = 1..m (Eq. 3)."""
    return [k / m for k in range(1, m + 1)]


def input_ig(model, clean, corrupt, alphas):
    """Plain IG at the embedding, independent of eap.py: per pair, (z - z') . mean over weights of dL/dz at the blend
    z' + a (z - z'), summed over positions and features. Returns (mean IG sum, mean L(x) - L(x'))."""
    with t.no_grad():
        _, act = model.run_with_cache(clean, names_filter=EMBED)
        _, act_c = model.run_with_cache(corrupt, names_filter=EMBED)
        delta_l = (metric(model(clean)) - metric(model(corrupt))).mean()
    z, z_c = act[EMBED], act_c[EMBED]
    n = len(clean)
    total = t.zeros((), dtype=z.dtype)
    for chunk in np.array_split(np.asarray(alphas), max(1, len(alphas) // 100)):
        # Every weight of the chunk in one batch: rows are (weight, pair).
        a = t.as_tensor(chunk, dtype=z.dtype)[:, None, None, None]
        blend = (z_c + a * (z - z_c)).reshape(-1, *z.shape[1:]).requires_grad_(True)
        loss = metric(model.run_with_hooks(clean.repeat(len(chunk), 1), fwd_hooks=[(EMBED, lambda x, hook: blend)]))
        g = t.autograd.grad(loss.sum(), blend)[0].reshape(len(chunk), *z.shape)
        total += ((z - z_c) * g).sum() / len(alphas)
    return float(total) / n, float(delta_l)


def patch_edge(model, clean, corrupt, edge, metric_fn=metric):
    """Mean metric on `clean` with only `edge` set to its corrupted value (activation patching of one edge)."""
    with eap._graph_hooks_on(model):
        with t.no_grad():
            _, cache = model.run_with_cache(corrupt)
        live = {}

        def remember(x, hook):
            live[hook.name] = x

        def patch(x, hook):
            x = x.clone()
            if edge.kind == "internal":
                new = head_part(cache[edge.receiver], edge.receiver_index)
            else:   # swap this sender's clean contribution to the input for its corrupted one
                diff = head_part(cache[edge.sender], edge.sender_index) - head_part(live[edge.sender], edge.sender_index)
                new = head_part(x, edge.receiver_index) + diff
            if len(edge.receiver_index) == 3:
                x[:, :, edge.receiver_index[2]] = new
            else:
                x[:] = new
            return x

        hooks = ([(edge.sender, remember)] if edge.kind == "addition" else []) + [(edge.receiver, patch)]
        with t.no_grad():
            return float(metric_fn(model.run_with_hooks(clean, fwd_hooks=hooks), t.arange(len(clean))).mean())


# ---- 4.1 definition -------------------------------------------------------------------------------------

@pytest.mark.parametrize("m", [1, 3, 5])
@pytest.mark.parametrize("normalization,attn_only", VARIANTS)
def test_matches_definition(normalization, attn_only, m):
    """The EAP-IG score of every edge, of every kind (embedding, head and MLP outputs into q/k/v inputs, MLP inputs
    and the final residual stream; q/k/v input -> q/k/v), equals Eq. 3 computed independently with autograd.

    Paper, Sec. 3, p. 4: "The EAP-IG score of an edge (u, v) is (z′_u − z_u) (1/m) Σ_{k=1}^{m}
    ∂L(z′ + (k/m)(z − z′)) / ∂z_v ." (Eq. 3) "where m is the number of steps used to approximate the integral, z is a
    sequence of token embeddings for one input, and z′ is the token embeddings of the distinct, baseline input."
    """
    model = tiny(normalization, attn_only, seed=1)
    clean, corrupt = tokens(5, 1), tokens(5, 2)
    ours, r = scores_of(model, clean, corrupt, ig_steps=m)
    ref, _ = reference_ig(model, clean, corrupt, metric, right_sum(m))
    assert set(ours) == set(ref)
    kinds = {(e.kind, e.receiver.split(".")[-1], e.sender.split(".")[-1]) for e in r["edges"]}
    assert len(kinds) >= (5 if attn_only else 9)                         # every kind of edge is present
    for k, v in ref.items():
        assert ours[k] == pytest.approx(v, rel=1e-9, abs=1e-12), k
    assert max(abs(v) for v in ref.values()) > 1e-3
    assert (r["ig_steps"], r["n_forward"], r["n_backward"]) == (m, 2 + m, m)


# ---- 4.2 m = 1 is EAP ----------------------------------------------------------------------------------

@pytest.mark.parametrize("normalization,attn_only", VARIANTS)
def test_one_step_is_eap(normalization, attn_only):
    """With m = 1, EAP-IG's scores equal EAP's for every edge; with the k = 0..m-1 sum (the authors' current code),
    m = 1 would instead take the gradient at the corrupted input, which is not EAP.

    Paper, App. C, p. 15: "note that at m = 1 step, EAP-IG is equivalent to EAP, which we plot as well."
    """
    model = tiny(normalization, attn_only, seed=2)
    clean, corrupt = tokens(5, 3), tokens(5, 4)
    eap_s, _ = scores_of(model, clean, corrupt)
    ig_s, _ = scores_of(model, clean, corrupt, ig_steps=1)
    keys = list(eap_s)
    np.testing.assert_allclose([ig_s[k] for k in keys], [eap_s[k] for k in keys], rtol=1e-10, atol=1e-13)
    left, _ = reference_ig(model, clean, corrupt, metric, [0.0])        # k = 0..m-1 at m = 1
    gap = max(abs(left[k] - eap_s[k]) for k in keys)
    assert gap > 1e-2 * max(abs(v) for v in eap_s.values()), gap


def test_one_step_is_eap_gpt2_small():
    """The same on GPT-2 small (float32, 10 random pairs of 10 tokens): m = 1 equals EAP to 1e-4 of the largest
    |score|.

    Paper, App. C, p. 15: "note that at m = 1 step, EAP-IG is equivalent to EAP, which we plot as well."
    """
    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cpu")
    g = t.Generator().manual_seed(0)
    clean, corrupt = t.randint(0, 50257, (10, 10), generator=g), t.randint(0, 50257, (10, 10), generator=g)
    ld = lambda logits, rows: logits[:, -1, 1000] - logits[:, -1, 2000]
    a = eap.edge_attribution_scores(model, clean, corrupt, ld)["scores"]
    b = eap.edge_attribution_scores(model, clean, corrupt, ld, ig_steps=1)["scores"]
    assert len(a) == 32923
    assert np.abs(a - b).max() <= 1e-4 * np.abs(a).max()


# ---- 4.3 completeness ----------------------------------------------------------------------------------

def test_input_ig_completeness():
    """Integrated gradients at the input embedding sum to L(x) - L(x') as m grows, with an error falling like 1/m
    (independent of eap.py; checks the path and the blend that EAP-IG builds on).

    Paper, Sec. 3, p. 4: "IG resolves this issue by cumulating the gradients along the straight-line path from s′ to
    s." "The IG score for an input token t is thus defined as the path integral of the gradients along the
    straight-line path from the baseline s′ to the input s"
    App. C, p. 16: "Sundararajan et al. (2017) recommends between 20 and 300 to approximate the integral within 5%."
    """
    model = tiny("LN", seed=3)
    clean, corrupt = tokens(4, 5), tokens(4, 6)
    err = {}
    for m in (200, 400, 1000):
        ig, delta_l = input_ig(model, clean, corrupt, right_sum(m))
        err[m] = abs(ig - delta_l)
    print(f"L(x) - L(x') = {delta_l:.5f}; |IG - dL| at m = 200, 400, 1000: {err[200]:.2e} {err[400]:.2e} {err[1000]:.2e}")
    assert abs(delta_l) > 0.1
    # 2e-3, not the plan's 1e-3: a right sum misses the integral by about (g(1) - g(0)) / (2m), which here is
    # 1.6e-3 |dL| at m = 1000 (the 1/m decay is exact: 7.9e-3, 3.9e-3, 1.6e-3, 3.9e-4 at m = 200, 400, 1000, 4000).
    assert err[1000] <= 2e-3 * abs(delta_l)
    assert 1.5 <= err[200] / err[400] <= 2.5


@pytest.mark.parametrize("normalization,attn_only", [("LN", False), (None, True)])
def test_embedding_edges_completeness(normalization, attn_only):
    """The scores of all edges out of the embedding sum to minus the input IG sum at every m (the embedding reaches
    L only through these edges), so for large m they sum to L(x') - L(x). For m = 1 (EAP) the sum is only a
    first-order estimate; both are printed.

    Paper, Sec. 3, p. 4: "IG resolves this issue by cumulating the gradients along the straight-line path from s′ to
    s." "The IG score for an input token t is thus defined as the path integral of the gradients along the
    straight-line path from the baseline s′ to the input s"
    App. C, p. 16: "Sundararajan et al. (2017) recommends between 20 and 300 to approximate the integral within 5%."
    """
    model = tiny(normalization, attn_only, seed=4)
    clean, corrupt = tokens(4, 7), tokens(4, 8)
    for m in (1, 5, 200):
        _, r = scores_of(model, clean, corrupt, ig_steps=m)
        total = sum(s for e, s in zip(r["edges"], r["scores"]) if e.sender == EMBED)
        ig, delta_l = input_ig(model, clean, corrupt, right_sum(m))
        print(f"m = {m}: sum of embedding-edge scores {total:.5f}, L(x') - L(x) = {-delta_l:.5f}")
        assert total == pytest.approx(-ig, rel=1e-9, abs=1e-12)
    assert abs(total + delta_l) <= 1e-2 * abs(delta_l)


# ---- 4.4 zero gradient at the clean input (Figure 1) ----------------------------------------------------

def one_unit_model(act_fn, pre_clean, pre_corrupt):
    """One layer, no LayerNorm, attention writes nothing, one MLP neuron whose pre-activation is pre_clean on the
    clean token (0) and pre_corrupt on the corrupted token (1); the metric is that neuron's output."""
    cfg = transformer_lens.HookedTransformerConfig(
        n_layers=1, n_heads=2, d_model=4, d_head=2, d_mlp=4, d_vocab=VOCAB, n_ctx=6, act_fn=act_fn,
        normalization_type=None, dtype=t.float64, device="cpu")
    model = transformer_lens.HookedTransformer(cfg)
    with t.no_grad():
        for p in model.parameters():
            p.zero_()
        model.W_E[0, 0], model.W_E[1, 0] = pre_clean, pre_corrupt      # feature 0 carries the pre-activation
        model.blocks[0].mlp.W_in[0, 0] = 1.0
        model.blocks[0].mlp.W_out[0, 1] = 1.0                           # the neuron writes to feature 1
        model.W_U[1, TOK_A] = 1.0                                       # metric = feature 1 at the last position
    model.eval()
    return model


@pytest.mark.parametrize("act_fn,pre_clean,pre_corrupt,eap_tol,ig_tol", [
    ("relu", -1.0, 2.0, 1e-12, 0.5),
    # 0.4, not the plan's 0.3: with m = 5 the right sum gives 1.29 against a true effect of 1.95 (34% off), since
    # GELU's slope changes fast on this path and the clean end (slope ~0) gets a full 1/5 weight.
    ("gelu", -4.0, 2.0, None, 0.4)])
def test_zero_gradient_at_clean_input(act_fn, pre_clean, pre_corrupt, eap_tol, ig_tol):
    """An MLP neuron that is off on the clean input (zero or near-zero slope) but on for the corrupted input: patching
    the embedding -> MLP edge changes the metric a lot, EAP scores the edge (near) 0, and EAP-IG (m = 5) scores it
    with the right sign and close to the patching effect.

    Paper, Fig. 1 caption, p. 2: "the flat derivative of the loss at z indicates near-zero importance, but changes in
    e’s activation clearly cause changes in the loss."
    Sec. 3, p. 4: "Sundararajan et al. note that if of one of the model’s internal activations has a zero gradient at
    s, that activation will not contribute to the attribution, even if the activation has a non-zero gradient at s′,
    and the difference in activations is significant"
    """
    model = one_unit_model(act_fn, pre_clean, pre_corrupt)
    clean, corrupt = t.zeros(2, 3, dtype=t.long), t.ones(2, 3, dtype=t.long)
    edge = eap.Edge("blocks.0.hook_mlp_in", (None,), EMBED, (None,), "addition")
    effect = patch_edge(model, clean, corrupt, edge) - patch_edge(model, clean, clean, edge)
    eap_s, _ = scores_of(model, clean, corrupt)
    ig_s, _ = scores_of(model, clean, corrupt, ig_steps=5)
    print(f"{act_fn}: patching effect {effect:.4f}, EAP {eap_s[edge[:4]]:.2e}, EAP-IG (m = 5) {ig_s[edge[:4]]:.4f}")
    assert abs(effect) > 1
    assert abs(eap_s[edge[:4]]) < (eap_tol if eap_tol is not None else 0.01 * abs(effect))
    assert np.sign(ig_s[edge[:4]]) == np.sign(effect)
    assert abs(ig_s[edge[:4]] - effect) <= ig_tol * abs(effect)


# ---- 4.5 KL divergence ---------------------------------------------------------------------------------

def test_kl_usable_with_ig_not_with_eap():
    """With the KL to the clean output as the metric, EAP's scores and the gradients at every receiver are 0, and so
    is the k = m step of EAP-IG (ig_steps = 1 gives all zeros); EAP-IG-KL (m = 5) gives nonzero scores that correlate
    with single-edge patching of the KL, and its top 12 of 58 edges contain the 3 with the largest patching effect.

    Paper, Sec. 3, p. 5: "However, EAP estimates the effect of patching using gradient of the metric when the
    unpatched model is run on the clean input; in this case, the KL-divergence (and its gradient) will be zero.
    EAP-IG uses blended inputs, for which the gradient is non-zero."
    """
    model = tiny("LN", seed=5)
    clean, corrupt = tokens(5, 9), tokens(5, 10)
    with t.no_grad():
        kl = eap.kl_to_clean_metric(model(clean))
    eap_s, r = scores_of(model, clean, corrupt, kl)
    assert max(abs(v) for v in eap_s.values()) < 1e-10
    _, grads = reference_ig(model, clean, corrupt, kl, [1.0])
    assert max(float(g.abs().max()) for g in grads.values()) <= 1e-10
    one, _ = scores_of(model, clean, corrupt, kl, ig_steps=1)
    assert max(abs(v) for v in one.values()) < 1e-10
    ig_s, _ = scores_of(model, clean, corrupt, kl, ig_steps=5)
    assert max(abs(v) for v in ig_s.values()) > 1e-3

    # EAP-IG-KL tracks single-edge patching of the KL, but only roughly: it shares out the KL along one path where
    # every edge moves at once, while patching moves one edge. Here the 2nd-largest patching effect (last MLP ->
    # logits, 0.107) gets EAP-IG 0.045, 11th of 58 (6th at m = 50), so we check top 12, not the plan's top 6.
    effect = {e[:4]: patch_edge(model, clean, corrupt, e, kl) for e in r["edges"]}
    top3 = sorted(effect, key=lambda k: -abs(effect[k]))[:3]
    top12 = set(sorted(ig_s, key=lambda k: -abs(ig_s[k]))[:12])
    assert set(top3) <= top12, (top3, top12)
    keys = list(effect)
    assert np.corrcoef([effect[k] for k in keys], [ig_s[k] for k in keys])[0, 1] > 0.7


# ---- 4.6 convergence in m ------------------------------------------------------------------------------

def test_converges_in_m():
    """EAP-IG scores converge as m grows: the distance to m = 400 shrinks for m = 2, 5, 10, 50, and m = 200 is within
    1% of m = 400.

    Paper, App. C, p. 16: "Our results (Figure 7) indicate that few steps are needed to attain high faithfulness."
    "All circuits found with m > 2 have similar, high, faithfulness across tasks."
    """
    model = tiny("LN", seed=6)
    clean, corrupt = tokens(4, 11), tokens(4, 12)
    s = {m: scores_of(model, clean, corrupt, ig_steps=m)[1]["scores"] for m in (2, 5, 10, 50, 200, 400)}
    dist = {m: np.linalg.norm(s[m] - s[400]) / np.linalg.norm(s[400]) for m in s}
    print("relative distance to m = 400:", {m: f"{d:.2e}" for m, d in dist.items()},
          f"| s_5 vs s_50: {np.linalg.norm(s[5] - s[50]) / np.linalg.norm(s[50]):.3f}")
    assert dist[2] > dist[5] > dist[10] > dist[50]
    assert dist[200] < 1e-2


# ---- 4.7 batches, null edges, frozen parameters --------------------------------------------------------

def test_batch_invariance_null_edges_frozen_parameters():
    """With m = 5: the same scores for batch sizes 1, 3 and all; all zeros when corrupt = clean; zero scores for edges
    out of a head that writes nothing and for the internal q edge of a head whose query is always 0; the same scores
    with every parameter frozen (requires_grad = False); model settings restored afterwards.

    Paper, Sec. 3, p. 4: "The EAP-IG score of an edge (u, v) is (z′_u − z_u) (1/m) Σ_{k=1}^{m}
    ∂L(z′ + (k/m)(z − z′)) / ∂z_v ." (Eq. 3)
    """
    model = tiny("LN", seed=7)
    with t.no_grad():
        model.blocks[0].attn.W_O[1].zero_()                              # head L0H1 writes nothing
        model.blocks[1].attn.W_Q[0].zero_()
        model.blocks[1].attn.b_Q[0].zero_()                              # head L1H0's query is always 0
    clean, corrupt = tokens(7, 13), tokens(7, 14)
    before = (model.cfg.use_attn_result, model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in)
    full, _ = scores_of(model, clean, corrupt, ig_steps=5)
    keys = list(full)
    for bs in (1, 3):
        split, _ = scores_of(model, clean, corrupt, ig_steps=5, batch_size=bs)
        np.testing.assert_allclose([split[k] for k in keys], [full[k] for k in keys], rtol=1e-10, atol=1e-13)
    assert (model.cfg.use_attn_result, model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in) == before

    out_of_dead = [v for k, v in full.items() if k[2:] == ("blocks.0.attn.hook_result", (None, None, 1))]
    assert len(out_of_dead) > 0 and np.allclose(out_of_dead, 0, atol=1e-12)
    assert full[("blocks.1.attn.hook_q", (None, None, 0), "blocks.1.hook_q_input", (None, None, 0))] == pytest.approx(0, abs=1e-12)
    assert max(abs(v) for v in full.values()) > 1e-3
    same, _ = scores_of(model, clean, clean, ig_steps=5)
    assert np.allclose(list(same.values()), 0, atol=1e-12)

    for p in model.parameters():
        p.requires_grad_(False)
    frozen, _ = scores_of(model, clean, corrupt, ig_steps=5)
    np.testing.assert_allclose([frozen[k] for k in keys], [full[k] for k in keys], rtol=1e-10, atol=1e-13)


# ---- 4.8 agreement with the authors' code --------------------------------------------------------------

def test_matches_authors_code():
    """Same scores as the authors' paper-era library (github.com/hannamw/EAP-IG at 0edbdd72, attribute_mem.attribute
    with integrated_gradients = m, k = 1..m) on the addition edges of a tiny model with GPT-2's tokenizer.

    Paper, Sec. 3, p. 4: "The EAP-IG score of an edge (u, v) is (z′_u − z_u) (1/m) Σ_{k=1}^{m}
    ∂L(z′ + (k/m)(z − z′)) / ∂z_v ." (Eq. 3)
    """
    pytest.skip("not implemented: the authors' code allocates tensors on 'cuda' and tokenizes strings, so it needs a "
                "CUDA machine and a checkout of github.com/hannamw/EAP-IG at 0edbdd72 (plan, 4.8)")
