"""Faithfulness of a circuit, as defined by Hanna, Pezzelle & Belinkov (2024, Sec. 2 and 4.2).

A circuit is a set of edges of ACDC's q/k/v-split graph (methods.eap.eap.edge_list). The model runs on the clean
prompt, and every component's input is rebuilt from its incoming edges: a kept edge carries the sender's output on
this (intervened) run, any other edge carries the sender's output on the corrupted prompt. With every edge kept this
is the clean run; with none kept it is the corrupted run. A head's internal edge (its q/k/v input -> its q/k/v), when
not kept, sets that q/k/v to its corrupted value.

Normalized faithfulness: (m - b') / (b - b'), with m the circuit's mean metric, b the full model's on the clean
prompts and b' the full model's on the corrupted prompts. 1 = the model's behaviour, 0 = the corrupted behaviour.

A component circuit (a set of heads, q/k/v inputs and MLPs) is the edge circuit that corrupts every edge into a
dropped component (`component_circuit_edges`). That is the same as patching the dropped components' outputs.
"""
import torch as t

from methods.eap.eap import _graph_hooks_on, edge_list


def _sender_order(cfg):
    """Sender outputs in forward order: embedding, layer-0 heads, MLP 0, layer-1 heads, ... (name, head or None)."""
    out = [("blocks.0.hook_resid_pre", None)]
    for layer in range(cfg.n_layers):
        out += [(f"blocks.{layer}.attn.hook_result", h) for h in range(cfg.n_heads)]
        if not cfg.attn_only:
            out.append((f"blocks.{layer}.hook_mlp_out", None))
    return out


def _head(index):
    return index[2] if len(index) == 3 else None


class EdgeCircuitEvaluator:
    """Mean metric and normalized faithfulness of edge circuits on fixed (clean, corrupt) prompt pairs."""

    def __init__(self, model, clean, corrupt, metric_fn, batch_size=None):
        """metric_fn(logits, pair_index) -> one value per prompt, pair_index being positions in `clean`."""
        self.model, self.clean, self.corrupt, self.metric_fn = model, clean, corrupt, metric_fn
        self.batch_size = batch_size or len(clean)
        cfg = model.cfg
        self.edges = edge_list(model)
        self.senders = _sender_order(cfg)
        self.sender_pos = {s: i for i, s in enumerate(self.senders)}
        self.sender_names = sorted({n for n, _ in self.senders})
        self.qkv_names = [f"blocks.{l}.attn.hook_{x}" for l in range(cfg.n_layers) for x in "qkv"]
        with t.no_grad():
            self.b = self._mean_metric(self.clean)            # full model, clean prompts
            self.b_corrupt = self._mean_metric(self.corrupt)  # full model, corrupted prompts
            # Every sender output and q/k/v on the corrupted prompts, per batch (reused by every circuit).
            self.corr = []
            with _graph_hooks_on(model):
                for b0 in range(0, len(clean), self.batch_size):
                    c = {}
                    model.run_with_hooks(corrupt[b0:b0 + self.batch_size], fwd_hooks=[
                        (n, lambda a, hook, c=c: c.__setitem__(hook.name, a.detach())) for n in self.sender_names + self.qkv_names])
                    self.corr.append(c)

    def _mean_metric(self, x):
        vals = [self.metric_fn(self.model(x[i:i + self.batch_size]), t.arange(i, i + len(x[i:i + self.batch_size])))
                for i in range(0, len(x), self.batch_size)]
        return float(t.cat(vals).cpu().double().mean())

    def _masks(self, kept):
        """For every receiving input, which senders' edges into it are NOT kept (those get corrupted values)."""
        cfg, n_s = self.model.cfg, len(self.senders)
        dev = self.clean.device
        heads = {}                                            # (layer, letter) -> [senders, heads] float mask
        for layer in range(cfg.n_layers):
            for x in "qkv":
                heads[(layer, x)] = t.ones(n_s, cfg.n_heads, device=dev)
        mlp = {layer: t.ones(n_s, device=dev) for layer in range(cfg.n_layers)}
        post = t.ones(n_s, device=dev)
        internal = {}                                         # (layer, letter) -> [heads] bool: q/k/v corrupted
        for layer in range(cfg.n_layers):
            for x in "qkv":
                internal[(layer, x)] = t.ones(cfg.n_heads, dtype=t.bool, device=dev)
        for e in kept:
            r, ri, s, si = e[0], tuple(e[1]), e[2], tuple(e[3])
            parts = r.split(".")
            if r.endswith(("hook_q", "hook_k", "hook_v")) and ".attn." in r:
                internal[(int(parts[1]), r[-1])][ri[2]] = False
                continue
            i = self.sender_pos[(s, _head(si))]
            if r.endswith("_input"):
                heads[(int(parts[1]), r.split("hook_")[1][0])][i, ri[2]] = 0
            elif r.endswith("hook_mlp_in"):
                mlp[int(parts[1])][i] = 0
            else:
                post[i] = 0
        return heads, mlp, post, internal

    def evaluate(self, kept_edges) -> dict:
        """Mean metric m of the circuit `kept_edges` (edges as (receiver, index, sender, index[, kind])) and its
        normalized faithfulness (m - b') / (b - b')."""
        model, cfg = self.model, self.model.cfg
        heads, mlp, post, internal = self._masks(kept_edges)
        vals = []
        with _graph_hooks_on(model), t.no_grad():
            for batch_i, b0 in enumerate(range(0, len(self.clean), self.batch_size)):
                x = self.clean[b0:b0 + self.batch_size]
                corr = self.corr[batch_i]
                ref = corr["blocks.0.hook_resid_pre"]
                # live - corrupted output of every sender, filled in forward order as the run reaches it
                buf = t.empty((len(self.senders),) + tuple(ref.shape), dtype=ref.dtype, device=ref.device)
                filled = [0]

                def on_sender(act, hook):
                    d = act - corr[hook.name]
                    if hook.name.endswith("hook_result"):
                        buf[filled[0]:filled[0] + d.shape[2]] = d.permute(2, 0, 1, 3)   # one row per head
                        filled[0] += d.shape[2]
                    else:
                        buf[filled[0]] = d
                        filled[0] += 1
                    return act

                def on_head_input(act, hook):
                    layer, x_ = int(hook.name.split(".")[1]), hook.name.split("hook_")[1][0]
                    n = filled[0]
                    return act - t.einsum("sbpd,sh->bphd", buf[:n], heads[(layer, x_)][:n].to(act.dtype))

                def on_mlp_in(act, hook):
                    n = filled[0]
                    return act - t.einsum("sbpd,s->bpd", buf[:n], mlp[int(hook.name.split(".")[1])][:n].to(act.dtype))

                def on_resid_post(act, hook):
                    n = filled[0]
                    return act - t.einsum("sbpd,s->bpd", buf[:n], post[:n].to(act.dtype))

                def on_qkv(act, hook):
                    layer, x_ = int(hook.name.split(".")[1]), hook.name[-1]
                    m = internal[(layer, x_)]
                    if not m.any():
                        return act
                    act = act.clone()
                    act[:, :, m] = corr[hook.name][:, :, m]
                    return act

                hooks = []
                for layer in range(cfg.n_layers):
                    if layer == 0:
                        hooks.append(("blocks.0.hook_resid_pre", on_sender))
                    hooks += [(f"blocks.{layer}.hook_{x_}_input", on_head_input) for x_ in "qkv"]
                    hooks += [(f"blocks.{layer}.attn.hook_{x_}", on_qkv) for x_ in "qkv"]
                    hooks.append((f"blocks.{layer}.attn.hook_result", on_sender))
                    if not cfg.attn_only:
                        hooks.append((f"blocks.{layer}.hook_mlp_in", on_mlp_in))
                        hooks.append((f"blocks.{layer}.hook_mlp_out", on_sender))
                hooks.append((f"blocks.{cfg.n_layers - 1}.hook_resid_post", on_resid_post))
                logits = model.run_with_hooks(x, fwd_hooks=hooks)
                vals.append(self.metric_fn(logits, t.arange(b0, b0 + len(x))))
        m = float(t.cat(vals).cpu().double().mean())
        return {"metric": m, "faithfulness": (m - self.b_corrupt) / (self.b - self.b_corrupt), "n_edges": len(kept_edges)}


def component_circuit_edges(model, components) -> list:
    """The edge circuit equal to keeping only `components`: labels L{l}H{h} (a whole head), L{l}H{h}.q/.k/.v (one
    input) or MLP{l}. Edges into a kept head input, a kept MLP or the final residual stream are kept, as is a kept
    input's internal edge; every edge into a dropped component is corrupted."""
    components = set(components)

    def kept_input(layer, head, letter):
        return f"L{layer}H{head}" in components or f"L{layer}H{head}.{letter}" in components

    out = []
    for e in edge_list(model):
        parts = e.receiver.split(".")
        if e.receiver.endswith("hook_resid_post"):
            out.append(e)
        elif e.receiver.endswith("hook_mlp_in"):
            if f"MLP{parts[1]}" in components:
                out.append(e)
        else:
            letter = e.receiver[-1] if e.kind == "internal" else e.receiver.split("hook_")[1][0]
            if kept_input(int(parts[1]), e.receiver_index[2], letter):
                out.append(e)
    return out
