"""Counterfactual Shapley values (L3 SVs, R-135 Def. 3.2) for the components of a TransformerLens model.

The network is treated as a known SCM (the paper's oracle setting), so phi is computed exactly, without
the bounds of Alg. 1. The mapping, explained with paper quotes in IMPLEMENTATION.md:

    unit u, baseline u' ~ P(U)   clean input x, corrupted input x' drawn independently from the task data
    endogenous V                 component outputs: blocks.L.attn.hook_result[:, :, h] and blocks.L.hook_mlp_out
    explanatory X (players)      all attention heads and MLPs (the embedding is not a player); or, with
                                 get_qkv_players, each head's query, key and value (blocks.L.attn.hook_q/k/v)
    abduction P(U | e)           a point mass: the forward pass is deterministic given the input
    Y_{Z(u')}(u)                 run on x, with each component in Z replaced by its output on x'; every other
                                 component recomputes from the patched residual stream (resample ablation)
    outcome Y                    the network's output. Y_{Z(u)}(u) = f(x), the output on x with nothing
                                 patched; Y_{Z(u')}(u) = f_{Z(x')}(x), the output on x with Z patched from x'
    NTE (Eq. 5)                  an NTE function of (patched output, clean output). Default, for single-value
                                 outputs: f(x) - f_{Z(x')}(x) on output 0, mean over non-BOS positions (signed).
                                 Categorical outputs have no default: the task supplies one (e.g. IOI's logit
                                 difference). kl_divergence exists only as an explicit option.

v(Z) = NTE(Z, Y | e) (Eq. 6) is the mean over (x, x') pairs of the per-pair NTEs (Eq. 5). The Shapley step
(Eq. 7) is linear, so phi is also the mean of the per-pair Shapley values; those are kept for a bootstrap.

Two estimators of the same phi:
    compute          exact: all 2^n coalitions per pair, Shapley weights (W). Feasible up to n ~ 16.
    compute_monte_carlo  Monte Carlo: sample coalitions with Owen's multilinear form of the Shapley value,
                         independently for each component. Scales to models too large to enumerate.

Benchmark-agnostic: needs a HookedTransformer and token tensors; whole-head players need use_attn_result=True.
"""
import time

import numpy as np
import torch as t

from .shapley import marginal_moments, sample_coalitions, shapley_weight_matrix


def get_players(model):
    """Explanatory variables X: (label, hook name, head index or None) for every head and MLP, forward order."""
    players = []
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            players.append((f"L{layer}H{head}", f"blocks.{layer}.attn.hook_result", head))
        players.append((f"MLP{layer}", f"blocks.{layer}.hook_mlp_out", None))
    return players


def get_qkv_players(model):
    """Explanatory variables X with each head split into its query, key and value inputs: (label, hook name, head)
    for L{l}H{h}.q / .k / .v and every MLP, forward order. Patching a head's q, k and v together equals patching
    the whole head."""
    assert model.cfg.n_key_value_heads in (None, model.cfg.n_heads), "grouped-query attention shares k/v heads"
    players = []
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            for letter in "qkv":
                players.append((f"L{layer}H{head}.{letter}", f"blocks.{layer}.attn.hook_{letter}", head))
        players.append((f"MLP{layer}", f"blocks.{layer}.hook_mlp_out", None))
    return players


# An NTE function maps (patched output f_{Z(x')}(x), clean output f(x), pair_index) to one NTE per row (Eq. 5).
# pair_index[r] is the position of row r's input pair in the full `clean` / `corrupt` arrays, so a task can look
# up per-prompt data such as answer tokens.


def output_difference(patched, clean, pair_index=None):
    """Eq. 5 for a single-value output: clean - patched on output 0, averaged over non-BOS positions. Signed."""
    return (clean[:, 1:, 0] - patched[:, 1:, 0]).mean(-1)


def kl_divergence(patched, clean, pair_index=None):
    """KL(softmax clean || softmax patched), averaged over non-BOS positions. A distance, not Eq. 5's difference:
    always >= 0 and unsigned. Only used when a caller passes it explicitly."""
    clean_lp, patched_lp = clean[:, 1:].log_softmax(-1), patched[:, 1:].log_softmax(-1)
    return (clean_lp.exp() * (clean_lp - patched_lp)).sum(-1).mean(-1)


def logit_diff(logits, correct, wrong, position=-1):
    """Per sequence: logit of the correct token minus logit of the wrong token [for IoI tasks!], at `position` (default: last)."""
    at = logits[:, position]
    return at.gather(-1, correct[:, None]).squeeze(-1) - at.gather(-1, wrong[:, None]).squeeze(-1)


def logit_diff_nte_fn(correct, wrong, position=-1):
    """Returns an NTE function: a measurement of how much patching lowers the logit difference between the correct and wrong token."""
    def nte_fn(patched, clean, pair_index):
        rows = pair_index.cpu()
        c, w = correct[rows].to(patched.device), wrong[rows].to(patched.device)
        return logit_diff(clean, c, w, position) - logit_diff(patched, c, w, position)
    return nte_fn


def default_nte_fn(categorical: bool):
    """The default NTE function: output_difference for single-value outputs. Categorical outputs have no default:
    the task must say how to reduce the output to a number (e.g. logit_diff_nte_fn)."""
    if categorical:
        raise ValueError("categorical outputs need an explicit nte_fn (e.g. a task's logit difference)")
    return output_difference


class CoalitionPatcher:
    """Evaluates Y_{Z(u')}(u) for a batch of (u, u') = (x, x') pairs and any coalition Z (bitmask)."""

    def __init__(self, model, players, x, x_corrupt):
        self.model, self.players, self.x = model, players, x
        self.hook_names = sorted({name for _, name, _ in players})
        # Z(u'): the factual values of every player in the baseline unit, one forward pass on x'.
        _, cache = model.run_with_cache(x_corrupt, names_filter=lambda name: name in self.hook_names)
        self.baseline = {name: cache[name] for name in self.hook_names}
        self.by_hook = {name: [(i, head) for i, (_, n, head) in enumerate(players) if n == name]
                        for name in self.hook_names}
        self.mask = 0
        self.hooks = [(name, self._patch) for name in self.hook_names]
        check_full_patch(model, self.hook_names, self.baseline, x, x_corrupt)

    def _patch(self, act, hook):
        # Runs at each component's output during the forward pass on the clean input x.
        # Components at this hook that are in the patched group (bit i of self.mask is 1 for component i):
        members = [(i, head) for i, head in self.by_hook[hook.name] if self.mask >> i & 1]
        if not members:
            return act                                  # none in the group: keep the output on x
        if any(head is None for _, head in members):   # an MLP in the group: use its whole output on x'
            return self.baseline[hook.name]
        # Heads in the group get their output on the corrupt input x'; the other heads keep their output on x.
        act = act.clone()
        for _, head in members:
            act[:, :, head] = self.baseline[hook.name][:, :, head]
        return act

    def run(self, mask: int):
        """Model output on x with the players in `mask` set to their values on x'."""
        self.mask = mask
        try:
            return self.model.run_with_hooks(self.x, fwd_hooks=self.hooks)
        finally:
            self.mask = 0


def check_full_patch(model, hook_names, baseline, x, x_corrupt):
    """Sanity check of the SCM mapping: setting every player and the embeddings to their x' values must
    reproduce the model's output on x' (all of V set to V(u') gives Y(u'))."""
    embeds = {}
    model.run_with_hooks(x_corrupt, fwd_hooks=[(n, lambda act, hook: embeds.setdefault(hook.name, act))
                                               for n in ("hook_embed", "hook_pos_embed")])
    hooks = [(name, lambda act, hook: baseline[hook.name]) for name in hook_names]
    hooks += [(n, lambda act, hook: embeds[hook.name]) for n in ("hook_embed", "hook_pos_embed")]
    assert t.allclose(model.run_with_hooks(x, fwd_hooks=hooks), model(x_corrupt), atol=1e-4)


def coalition_values(model, players, x, x_corrupt, categorical, nte_fn=None, first_pair=0):
    """For every pair (x[p], x_corrupt[p]) and every group of components, the group's NTE (Eq. 5): the change
    in the model's output on x[p] when that group is switched to its outputs on x_corrupt[p].
    nte_fn: optional NTE function (see default_nte_fn); x[0] is pair `first_pair` of the full data."""
    nte_fn = nte_fn or default_nte_fn(categorical)
    pair_index = t.arange(first_pair, first_pair + len(x))
    # Store every component's output on the corrupt inputs: what a component is switched to when patched.
    patcher = CoalitionPatcher(model, players, x, x_corrupt)
    clean_out = model(x)                                # the unpatched output, the reference point

    # Patching no components must leave the output unchanged.
    assert nte_fn(patcher.run(0), clean_out, pair_index).abs().max() < 1e-6


    values = t.zeros(len(x), 2 ** len(players))

    # Computes values[p, mask]: the NTE of the group named by `mask`, measured on inputs x[p] and x_corrupt[p].
    # `p` is the row index of the input pair: x[p] is a clean input and x_corrupt[p] is its corrupt input.
    # `mask` is an integer whose binary digits say which components are in the group (bit i = 1 means
    # players[i] is in). Column 0 = no components = 0.
    # Counting mask = 1 .. 2^n - 1 visits every non-empty group of the n components exactly once.
    for mask in range(1, 2 ** len(players)):
        # Run on x with that group patched, then compare to the clean output with the NTE function.
        values[:, mask] = nte_fn(patcher.run(mask), clean_out, pair_index)

    return values.numpy().astype(np.float64)


def compute(model, clean, corrupt, categorical: bool, batch_size=8192, n_bootstrap=1000, seed=0, verbose=True,
            nte_fn=None, players=None):
    """Exact L3 SVs of every head and MLP over all 2^n coalitions, for the pairs (clean[i], corrupt[i]).

    Returns a dict with: players (labels); phi (Eq. 7 on the pair-averaged v); phi_pairs (per-pair Shapley
    values); phi_ci95 (bootstrap over pairs); delta_var (Var[Delta_X], the second component of the extended
    L3 SV, Def. A.16); v_mean (v(Z) for every bitmask); v_all = v(X); n_pairs; runtime_s.
    nte_fn: NTE function (see default_nte_fn); defaults to output_difference, required for categorical outputs.
    players: the components to score (default get_players: every head and MLP; get_qkv_players splits heads).
    """
    # Players: the explanatory variables X (default every head and MLP), n = |X|. Coalitions Z ⊆ X are bitmasks.
    players = players or get_players(model)
    n = len(players)

    # n_pairs: the number samples (u, u') used for the expectation in Eq. 6,
    n_pairs = len(clean)
    start = time.time()

    # W (2^n x n): Eq. 7 as a matrix. Under π ~ Unif(Π_X), the event π_{<X} = S has probability
    # w(|S|) = |S|! (n - |S| - 1)! / n!, so ϕ_X = Σ_{S ⊆ X \ {X}} w(|S|) [v(S ∪ {X}) - v(S)] = (v @ W)_X.
    W = shapley_weight_matrix(n)

    phi_pairs, second_sum, v_sum = [], np.zeros(n), np.zeros(2 ** n)
    with t.inference_mode():
        for i in range(0, n_pairs, batch_size):
            # v[p, Z] = NTE(Z, Y | u'_p -> u_p) = Y_{Z(u_p)}(u_p) - Y_{Z(u'_p)}(u_p)    (Eq. 5)
            # for every pair p in the batch and every coalition Z ⊆ X (all 2^n bitmasks): the unit-level
            # value function of pair p. Y_{Z(u'_p)}(u_p) is the run on x_p with the components in Z set to
            # their outputs on x'_p, and Y_{Z(u_p)}(u_p) is the unpatched run on x_p, so v[p, ∅] = 0.
            v = coalition_values(model, players, clean[i:i + batch_size], corrupt[i:i + batch_size], categorical,
                                 nte_fn, first_pair=i)

            # phi_pairs[p, X] = ϕ_X for pair p alone: Eq. 7 applied to the unit-level value function
            #     ϕ_X(u_p, u'_p) = E_{π ~ Unif(Π_X)} [ NTE(π_{≤X}, Y | u'_p -> u_p) - NTE(π_{<X}, Y | u'_p -> u_p) ].
            # Eq. 7 is linear in v, so averaging these over pairs gives Eq. 7 on the averaged v of Eq. 6:
            # ϕ_X^{L3} = (1/n_pairs) Σ_p phi_pairs[p, X]. Kept per pair for the bootstrap CI.
            phi_pairs.append(v @ W)

            # second_sum[X] = Σ_p E_π[ Δ_X^2 | u_p, u'_p ], where Δ_X = v(π_{≤X}) - v(π_{<X}) is the marginal
            # NTE contribution of Def. A.16. Divided by n_pairs it is E[Δ_X^2] over (π, u, u'), so
            # Var[Δ_X] = E[Δ_X^2] - (ϕ_X^{L3})^2, the second component of the extended L3 SV (Eq. 28).
            second_sum += marginal_moments(v)[1].sum(0)

            # v_sum[Z] = Σ_p NTE(Z, Y | u'_p -> u_p); / n_pairs gives v(Z) = NTE(Z, Y | e) of Eq. 6.
            v_sum += v.sum(0)
            if verbose:
                print(f"  pairs {i + len(v)}/{n_pairs} ({time.time() - start:.0f}s)", flush=True)
    phi_pairs = np.concatenate(phi_pairs)
    v_mean = v_sum / n_pairs
    phi = phi_pairs.mean(0)
    # Efficiency (Cor. A.18): sum_X phi_X = v(X) - v(empty), and v(empty) = 0.
    assert np.isclose(phi.sum(), v_mean[-1] - v_mean[0], rtol=1e-4, atol=1e-9)

    rng = np.random.default_rng(seed)
    boot = np.stack([phi_pairs[rng.integers(0, n_pairs, n_pairs)].mean(0) for _ in range(n_bootstrap)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "players": [label for label, _, _ in players],
        "phi": phi,
        "phi_pairs": phi_pairs,
        "phi_ci95": (lo, hi),
        "delta_var": np.maximum(second_sum / n_pairs - phi ** 2, 0.0),
        "v_mean": v_mean,
        "v_all": float(v_mean[-1]),
        "n_pairs": n_pairs,
        "runtime_s": round(time.time() - start, 1),
    }


# ---------------------------------------------------------------------------------------------------------
# Monte Carlo Shapley values by sampling coalitions
# ---------------------------------------------------------------------------------------------------------

class RowPatcher:
    """Like CoalitionPatcher, but each batch row has its own pair and coalition: row r runs clean input
    x[rows[r]] with the components in masks[r] set to their outputs on corrupt input x_corrupt[rows[r]]."""

    def __init__(self, model, players, x, x_corrupt, nte_fn, first_pair=0):
        """nte_fn: NTE function (see default_nte_fn). x[0] is pair `first_pair` of the full data."""
        self.model, self.players, self.x = model, players, x
        self.nte_fn, self.first_pair = nte_fn, first_pair
        self.hook_names = sorted({name for _, name, _ in players})
        _, cache = model.run_with_cache(x_corrupt, names_filter=lambda name: name in self.hook_names)
        self.baseline = {name: cache[name] for name in self.hook_names}
        check_full_patch(model, self.hook_names, self.baseline, x, x_corrupt)
        self.clean_out = model(x)
        self.by_hook = {name: [(i, head) for i, (_, n, head) in enumerate(players) if n == name]
                        for name in self.hook_names}
        self.hooks = [(name, self._patch) for name in self.hook_names]
        self.rows = self.masks = None

    def _patch(self, act, hook):
        # Clone + indexed assignment rather than t.where: on MPS, t.where with a broadcast mask on the strided
        # hook_result returned the wrong branch (observed with torch 2.3.1).
        members = [(i, head) for i, head in self.by_hook[hook.name] if self.masks[:, i].any()]
        if not members:
            return act
        act = act.clone()
        base = self.baseline[hook.name]
        for i, head in members:
            rows = self.masks[:, i].nonzero().squeeze(1)       # batch rows whose coalition contains player i
            src = self.rows[rows].to(base.device)              # their pair index into the x' cache
            rows = rows.to(act.device)
            if head is None:                                   # an MLP output is replaced whole
                act[rows] = base[src]
            else:
                act[rows, :, head] = base[src, :, head]
        return act

    def values(self, rows, masks):
        """NTE(Z_r | x'_{p_r} -> x_{p_r}) for every row r (Eq. 5): row r's clean output vs its patched output."""
        self.rows, self.masks = rows, masks
        try:
            out = self.model.run_with_hooks(self.x[rows.to(self.x.device)], fwd_hooks=self.hooks)
        finally:
            self.rows = self.masks = None
        return self.nte_fn(out, self.clean_out[rows.to(self.clean_out.device)], rows + self.first_pair)


def compute_group_ntes(patcher, pair_indices, groups, row_batch):
    """NTE of each group g: the components in groups[g] (a bool mask over components) patched, run on input
    pair pair_indices[g]. Evaluates row_batch groups per forward pass."""
    return np.concatenate([
        patcher.values(t.from_numpy(pair_indices[r:r + row_batch]),
                       t.from_numpy(groups[r:r + row_batch])).cpu().double().numpy()
        for r in range(0, len(groups), row_batch)])


def compute_monte_carlo(model, clean, corrupt, categorical: bool, n_samples=100, pair_batch=256, row_batch=8192,
                        n_bootstrap=1000, seed=0, verbose=True, nte_fn=None, players=None):
    r"""Monte Carlo estimate of L3 Shapley values of every head and MLP, for the pairs (clean[i], corrupt[i]).

    Uses Owen's multilinear form of the Shapley value:
        phi_i = E_{q ~ Unif[0,1]} E_{S ~ Bern(q)^{N \ {i}}} [ v(S ∪ {i}) - v(S) ]
    where N is all components and v(S) is the NTE of group S. For each pair and each component i, draw
    n_samples groups S of the other components (q uniform, then each in S with probability q) and record
    i's marginal v(S ∪ {i}) - v(S). Each component gets its own independent draws. Cost per pair:
    2 * n * n_samples + 1 patched forward passes.

    Returns:
      phi         (n,) Shapley value estimate: mean marginal over samples and pairs
      phi_pairs   (P, n) per-pair estimates: mean over that pair's samples
      deltas      (P, n_samples, n) every sampled marginal
      phi_ci95    95% bootstrap interval, resampling pairs
      se_tot      (n,) standard error from pairs and coalition sampling together
      se_mc       (n,) standard error from coalition sampling alone
      delta_var   (n,) Var[Delta_i] over coalitions and pairs: mean squared marginal minus phi^2
      v_all       NTE of all components together, averaged over pairs (the sum phi should approach)
      players, n_pairs, n_samples, n_passes, runtime_s
    nte_fn: NTE function (see default_nte_fn); defaults to output_difference, required for categorical outputs.
    players: the components to score (default get_players: every head and MLP; get_qkv_players splits heads).
    """
    players = players or get_players(model)
    n, n_pairs = len(players), len(clean)
    rng = np.random.default_rng(seed)
    start = time.time()

    deltas = np.zeros((n_pairs, n_samples, n))
    v_all = np.zeros(n_pairs)
    n_passes = 0
    with t.inference_mode():
        for c0 in range(0, n_pairs, pair_batch):
            patcher = RowPatcher(model, players, clean[c0:c0 + pair_batch], corrupt[c0:c0 + pair_batch],
                                 nte_fn or default_nte_fn(categorical), first_pair=c0)
            k = len(patcher.x)
            n_passes += 2 * k                           # the corrupt-input cache and the clean output

            # Patching no components must leave the output unchanged.
            assert patcher.values(t.arange(k), t.zeros(k, n, dtype=t.bool)).abs().max() < 1e-6

            # without[p, i, s]: a random group of the components other than i, for pair p and sample s.
            # with_i[p, i, s]: the same group with component i added.
            without = np.array([[sample_coalitions(n, i, n_samples, rng) for i in range(n)] for _ in range(k)])
            with_i = without | np.eye(n, dtype=bool)[None, :, None, :]

            # Compute the NTE of every group on its own pair. Component i's marginal in sample s is v(S ∪ {i}) - v(S).
            # The groups are flattened into one list; pair_indices[g] is the input pair group g is run on.
            pair_indices = np.repeat(np.arange(k), n * n_samples)
            v_without = compute_group_ntes(patcher, pair_indices, without.reshape(-1, n), row_batch)
            v_with = compute_group_ntes(patcher, pair_indices, with_i.reshape(-1, n), row_batch)
            deltas[c0:c0 + k] = (v_with - v_without).reshape(k, n, n_samples).transpose(0, 2, 1)

            # The NTE of all components together, for v_all.
            v_all[c0:c0 + k] = compute_group_ntes(patcher, np.arange(k), np.ones((k, n), dtype=bool), row_batch)
            n_passes += 2 * k * n * n_samples + k
            if verbose:
                elapsed = time.time() - start
                eta = elapsed / (c0 + k) * (n_pairs - c0 - k)
                print(f"  pairs {c0 + k}/{n_pairs}, {n_passes} passes ({elapsed:.0f}s, about {eta:.0f}s left)",
                      flush=True)

    phi_pairs = deltas.mean(1)
    phi = phi_pairs.mean(0)
    se_tot = phi_pairs.std(0, ddof=1) / np.sqrt(n_pairs) if n_pairs > 1 else np.full(n, np.nan)
    se_mc = (np.sqrt(deltas.var(1, ddof=1).mean(0) / (n_pairs * n_samples)) if n_samples > 1
             else np.full(n, np.nan))

    boot = np.stack([phi_pairs[rng.integers(0, n_pairs, n_pairs)].mean(0) for _ in range(n_bootstrap)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "players": [label for label, _, _ in players],
        "phi": phi,
        "phi_pairs": phi_pairs,
        "deltas": deltas,
        "phi_ci95": (lo, hi),
        "se_tot": se_tot,
        "se_mc": se_mc,
        "delta_var": np.maximum((deltas ** 2).mean((0, 1)) - phi ** 2, 0.0),
        "v_all": float(v_all.mean()),
        "n_pairs": n_pairs,
        "n_samples": n_samples,
        "n_passes": n_passes,
        "runtime_s": round(time.time() - start, 1),
    }
