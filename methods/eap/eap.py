"""Edge Attribution Patching (EAP; Syed, Rager & Conmy 2023, arXiv 2310.10348) for TransformerLens models.

For every edge E of the model's computational graph, EAP estimates the effect of patching E alone to its value on
the corrupted input x' (activation patching) by a first-order Taylor expansion around the clean input x (Eq. 2):

    score(E) = (e(x') - e(x)) . dL/de at x,      averaged over the (x, x') pairs,

where L is a task metric (e.g. the logit difference; not KL, whose gradient is zero at x). Circuits are the top-k
edges by |score|, for every k. Positive score: patching E is estimated to raise L.

The graph is ACDC's (Conmy et al. 2023), with each head split into its query, key and value inputs. Edges, in
ACDC's format (receiver name, receiver index, sender name, sender index), indices as tuples:
    from the embedding (blocks.0.hook_resid_pre), a head's output (blocks.L.attn.hook_result[h]) or an MLP's output
    (blocks.L.hook_mlp_out) into a later head's query/key/value input (blocks.L.hook_q_input[h], ...), an MLP's input
    (blocks.L.hook_mlp_in) or the final residual stream:  "addition" edges;
    from a head's q/k/v input to its q/k/v (blocks.L.hook_q_input[h] -> blocks.L.attn.hook_q[h]):  "internal" edges.
For an addition edge the gradient is taken at the receiving input, which is the sum of its incoming edges, so one
backward pass gives every edge's gradient (App. F). Works for any HookedTransformer (with or without MLPs or
LayerNorm), so the same code runs on IOI, InterpBench and TracrBench models.

EAP-IG (Hanna, Pezzelle & Belinkov 2024, arXiv 2403.17806, Eq. 3) is the same score with the gradient averaged over
m runs on embeddings blended from corrupted to clean (ig_steps = m), following the paper's k = 1..m.
"""
from contextlib import contextmanager
from typing import Callable, NamedTuple

import numpy as np
import torch as t

HEAD = "head"           # index tuple (None, None, h)
WHOLE = (None,)         # index tuple of a non-head node


class Edge(NamedTuple):
    receiver: str
    receiver_index: tuple
    sender: str
    sender_index: tuple
    kind: str           # "addition" or "internal"


def _senders(cfg, upto_layer, include_same_layer_heads):
    """Every output that feeds a receiver in layer `upto_layer`, in forward order: (hook name, head or None)."""
    out = [("blocks.0.hook_resid_pre", None)]
    for layer in range(upto_layer + 1):
        if layer < upto_layer or include_same_layer_heads:
            out += [(f"blocks.{layer}.attn.hook_result", h) for h in range(cfg.n_heads)]
        if layer < upto_layer and not cfg.attn_only:
            out.append((f"blocks.{layer}.hook_mlp_out", None))
    return out


def _index(head):
    return (None, None, head) if head is not None else WHOLE


def edge_list(model) -> list:
    """All edges of ACDC's q/k/v-split graph of `model`, receivers in forward order."""
    cfg = model.cfg
    edges = []
    for layer in range(cfg.n_layers):
        for letter in "qkv":
            for h in range(cfg.n_heads):
                for s, sh in _senders(cfg, layer, include_same_layer_heads=False):
                    edges.append(Edge(f"blocks.{layer}.hook_{letter}_input", _index(h), s, _index(sh), "addition"))
                edges.append(Edge(f"blocks.{layer}.attn.hook_{letter}", _index(h),
                                  f"blocks.{layer}.hook_{letter}_input", _index(h), "internal"))
        if not cfg.attn_only:
            for s, sh in _senders(cfg, layer, include_same_layer_heads=True):
                edges.append(Edge(f"blocks.{layer}.hook_mlp_in", WHOLE, s, _index(sh), "addition"))
    last = cfg.n_layers - 1
    senders = _senders(cfg, last, include_same_layer_heads=True)
    if not cfg.attn_only:
        senders.append((f"blocks.{last}.hook_mlp_out", None))
    for s, sh in senders:
        edges.append(Edge(f"blocks.{last}.hook_resid_post", WHOLE, s, _index(sh), "addition"))
    return edges


@contextmanager
def _graph_hooks_on(model):
    """Expose head outputs, split q/k/v inputs and MLP inputs as hook points; restore the settings afterwards."""
    cfg = model.cfg
    saved = (cfg.use_attn_result, cfg.use_split_qkv_input, cfg.use_hook_mlp_in)
    model.set_use_attn_result(True)
    model.set_use_split_qkv_input(True)
    if not cfg.attn_only:
        model.set_use_hook_mlp_in(True)
    try:
        yield
    finally:
        model.set_use_attn_result(saved[0])
        model.set_use_split_qkv_input(saved[1])
        if not cfg.attn_only:
            model.set_use_hook_mlp_in(saved[2])


def _hook_names(cfg):
    """(sender outputs, receiving inputs, q/k/v) hook names, for caching activations and gradients."""
    senders = ["blocks.0.hook_resid_pre"] + [f"blocks.{l}.attn.hook_result" for l in range(cfg.n_layers)]
    receivers = [f"blocks.{l}.hook_{x}_input" for l in range(cfg.n_layers) for x in "qkv"]
    if not cfg.attn_only:
        senders += [f"blocks.{l}.hook_mlp_out" for l in range(cfg.n_layers)]
        receivers += [f"blocks.{l}.hook_mlp_in" for l in range(cfg.n_layers)]
    receivers.append(f"blocks.{cfg.n_layers - 1}.hook_resid_post")
    qkv = [f"blocks.{l}.attn.hook_{x}" for l in range(cfg.n_layers) for x in "qkv"]
    return senders, receivers, qkv


def _batch_scores(cfg, corr, clean_act, grad) -> dict:
    """Sum over a batch of grad * (corrupt - clean) for every edge, keyed by (receiver, index, sender, index)."""
    # Every sender's output difference, stacked in forward order: embedding, layer-0 heads, MLP 0, layer-1 heads, ...
    # The senders of a receiver in layer l are then a prefix of this stack.
    names, parts, prefix = [], [], {}
    for layer in range(-1, cfg.n_layers):
        if layer == -1:
            parts.append((corr["blocks.0.hook_resid_pre"] - clean_act["blocks.0.hook_resid_pre"])[None])
            names.append(("blocks.0.hook_resid_pre", WHOLE))
            continue
        prefix[("heads_before", layer)] = len(names)
        hr = f"blocks.{layer}.attn.hook_result"
        parts.append((corr[hr] - clean_act[hr]).permute(2, 0, 1, 3))           # [heads, batch, pos, d]
        names += [(hr, (None, None, h)) for h in range(cfg.n_heads)]
        prefix[("mlp_of", layer)] = len(names)
        if not cfg.attn_only:
            mo = f"blocks.{layer}.hook_mlp_out"
            parts.append((corr[mo] - clean_act[mo])[None])
            names.append((mo, WHOLE))
    diffs = t.cat(parts)                                                          # [senders, batch, pos, d]

    out = {}
    for layer in range(cfg.n_layers):
        n_before = prefix[("heads_before", layer)]                                # embedding + all of layers < l
        for letter in "qkv":
            receiver = f"blocks.{layer}.hook_{letter}_input"
            s = t.einsum("sbpd,bphd->sh", diffs[:n_before], grad[receiver]).cpu().double().numpy()
            for i in range(n_before):
                for h in range(cfg.n_heads):
                    out[(receiver, (None, None, h)) + names[i]] = float(s[i, h])
            q = f"blocks.{layer}.attn.hook_{letter}"
            internal = ((corr[q] - clean_act[q]) * grad[q]).sum((0, 1, 3)).cpu().double().numpy()
            for h in range(cfg.n_heads):
                out[(q, (None, None, h), receiver, (None, None, h))] = float(internal[h])
        if not cfg.attn_only:
            receiver = f"blocks.{layer}.hook_mlp_in"
            n = prefix[("mlp_of", layer)]                                         # + this layer's heads
            s = t.einsum("sbpd,bpd->s", diffs[:n], grad[receiver]).cpu().double().numpy()
            for i in range(n):
                out[(receiver, WHOLE) + names[i]] = float(s[i])
    receiver = f"blocks.{cfg.n_layers - 1}.hook_resid_post"
    s = t.einsum("sbpd,bpd->s", diffs, grad[receiver]).cpu().double().numpy()
    for i, name in enumerate(names):
        out[(receiver, WHOLE) + name] = float(s[i])
    return out


def edge_attribution_scores(model, clean, corrupt, metric_fn: Callable, batch_size: int = None,
                            ig_steps: int = None) -> dict:
    """EAP score of every edge (Eq. 2), averaged over the pairs (clean[i], corrupt[i]); with ig_steps = m, the
    EAP-IG score instead (Hanna et al. 2024, Eq. 3): the gradient is averaged over m runs whose embedding is
    z' + (k/m)(z - z'), k = 1..m, between the corrupted (z') and clean (z) embeddings. m = 1 gives EAP.

    metric_fn(logits, pair_index) -> one value of L per row, where pair_index[r] is row r's position in the full
    `clean` / `corrupt` arrays (to look up per-prompt answers). Returns {"edges": [Edge, ...], "scores": (n_edges,)
    float64 array, "n_pairs", "n_forward", "n_backward", "ig_steps"}.
    """
    if ig_steps is not None:
        assert ig_steps >= 1 and clean.shape == corrupt.shape, "EAP-IG needs m >= 1 and prompts of equal length"
    edges = edge_list(model)
    cfg = model.cfg
    n_pairs = len(clean)
    batch_size = batch_size or n_pairs
    totals = np.zeros(len(edges))
    sender_names, receiver_names, qkv_names = _hook_names(cfg)
    n_forward = n_backward = 0
    embed = "blocks.0.hook_resid_pre"

    with _graph_hooks_on(model):
        for b0 in range(0, n_pairs, batch_size):
            x, xc = clean[b0:b0 + batch_size], corrupt[b0:b0 + batch_size]
            rows = t.arange(b0, b0 + len(x))

            # Corrupted run: sender outputs and q/k/v on x'.
            corr = {}
            with t.no_grad():
                model.run_with_hooks(xc, fwd_hooks=[(n, lambda a, hook: corr.__setitem__(hook.name, a.detach()))
                                                    for n in sender_names + qkv_names])
            clean_act, grad = {}, {}
            remember = [(n, lambda a, hook: clean_act.__setitem__(hook.name, a.detach())) for n in sender_names + qkv_names]
            if ig_steps is None:
                # EAP. Clean run: the same activations on x, and the gradient of L at every receiving input and q/k/v.
                bwd = [(n, lambda g, hook: grad.__setitem__(hook.name, g.detach())) for n in receiver_names + qkv_names]
                with t.enable_grad(), model.hooks(fwd_hooks=remember, bwd_hooks=bwd):
                    metric_fn(model(x), rows).sum().backward()
                n_forward, n_backward = n_forward + 2, n_backward + 1
            else:
                # EAP-IG. Clean run for the activations; then m runs on blended embeddings, summing the gradients.
                with t.no_grad():
                    model.run_with_hooks(x, fwd_hooks=remember)
                z, z_corr = clean_act[embed], corr[embed]

                def add_grad(g, hook):
                    grad[hook.name] = grad[hook.name] + g.detach() if hook.name in grad else g.detach().clone()

                bwd = [(n, add_grad) for n in receiver_names + qkv_names]
                for k in range(1, ig_steps + 1):
                    # lerp(z', z, 1) is exactly z, so the last step runs on the clean embedding.
                    blend = t.lerp(z_corr, z, k / ig_steps).requires_grad_(True)
                    with t.enable_grad(), model.hooks(fwd_hooks=[(embed, lambda a, hook, b=blend: b)], bwd_hooks=bwd):
                        metric_fn(model(x), rows).sum().backward()
                    model.zero_grad(set_to_none=True)
                grad = {n: g / ig_steps for n, g in grad.items()}
                n_forward, n_backward = n_forward + 2 + ig_steps, n_backward + ig_steps
            model.zero_grad(set_to_none=True)

            # score(E) summed over this batch: sum over rows, positions and features of grad * (corrupt - clean).
            batch_scores = _batch_scores(cfg, corr, clean_act, grad)
            for e_i, e in enumerate(edges):
                totals[e_i] += batch_scores[e[:4]]
            del corr, clean_act, grad

    return {"edges": edges, "scores": totals / n_pairs, "n_pairs": n_pairs, "n_forward": n_forward,
            "n_backward": n_backward, "ig_steps": ig_steps}


def kl_to_clean_metric(clean_logits, position=-1):
    """A metric for EAP-IG: per prompt, KL from the clean model's next-token distribution at `position` to the
    current one. Zero, with zero gradient, on the clean input, so plain EAP cannot use it."""
    def metric(logits, pair_index):
        p = clean_logits[pair_index.to(clean_logits.device), position].log_softmax(-1).to(logits.device)
        q = logits[:, position].log_softmax(-1)
        return (p.exp() * (p - q)).sum(-1)
    return metric


def top_k(edges, scores, k):
    """The k edges with the largest |score| (ties broken by edge order)."""
    order = np.argsort(-np.abs(np.asarray(scores)), kind="stable")
    return [edges[i] for i in order[:k]]


def entry_ranks(edges, scores, labels_of: Callable) -> dict:
    """For each label (e.g. a head), the smallest k at which the top-k edges contain an edge carrying that label.
    Top-k circuits are nested, so ranking labels by this k gives the ROC of sweeping k."""
    order = np.argsort(-np.abs(np.asarray(scores)), kind="stable")
    first = {}
    for k, i in enumerate(order, start=1):
        for label in labels_of(edges[i]):
            first.setdefault(label, k)
    return first
