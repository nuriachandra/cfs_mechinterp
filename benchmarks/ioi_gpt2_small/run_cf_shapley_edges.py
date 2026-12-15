#!/usr/bin/env python
"""CF Shapley on IOI in GPT-2 small with edges as players (methods/cf_shapley: get_edge_players, EdgeRowPatcher),
logit difference as the outcome, per-player Monte Carlo draws as in the component games.

Games:
  full        all 32,923 edges of ACDC's q/k/v-split graph
  restricted  edges among the top --top-heads heads of the whole-head game (--candidates), all MLPs, the embedding
              and the final residual stream, plus those heads' internal q/k/v edges; other edges are never patched

Runs in shards of prompt pairs so that several processes or GPUs can work at once and a stopped run can resume:
each shard is saved as <out>/shard_<first pair>.npz and skipped if present. Give each process its own --pairs range
(e.g. 0:50 on one GPU, 50:100 on another). Then --combine merges the shards into
results/cf_shapley_edges_<game>_m<m>.json (every edge with its phi, 0 for edges outside the game) and
results/cf_shapley_edges_<game>_m<m>_phi_pairs.npy (per-pair phi of the players, for the bootstrap).

Usage:
  run_cf_shapley_edges.py --game restricted --n-samples 20 --pairs 0:100
  run_cf_shapley_edges.py --game full --n-samples 10 --pairs 0:50      (and 50:100 in a second process)
  run_cf_shapley_edges.py --game full --n-samples 10 --combine
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")
from benchmarks.ioi_gpt2_small import ioi_gpt2_small as ioi  # noqa: E402
from methods.cf_shapley import cf_shapley  # noqa: E402


def candidate_components(path, top_heads):
    """The top heads of the whole-head game by |phi|, and all MLPs."""
    r = json.load(open(path))
    heads = [(abs(p), lab) for lab, p in zip(r["players"], r["phi"]) if not lab.startswith("MLP")]
    return {lab for _, lab in sorted(heads, reverse=True)[:top_heads]} | {f"MLP{l}" for l in range(12)}


def players_for(model, a):
    if a.game == "full":
        return cf_shapley.get_edge_players(model), None
    comps = candidate_components(a.candidates, a.top_heads)
    return cf_shapley.get_edge_players(model, components=comps), sorted(comps)


def shard_summary(deltas):
    """What a shard saves from its sampled marginals deltas (pairs, samples, players): per pair, the mean marginal,
    the mean squared marginal, and the variance of the marginals across samples."""
    m = deltas.shape[1]
    return {"phi_pairs": deltas.mean(1), "mean_sq": (deltas ** 2).mean(1),
            "var_within": deltas.var(1, ddof=1) if m > 1 else np.zeros_like(deltas[:, 0])}


def check_shards(shards, want, lo, hi):
    """Refuse to pool shards made with different settings, with a pair in two shards, or not covering pairs lo:hi."""
    for i, sh in enumerate(shards):
        got = json.loads(str(sh["settings"]))
        assert got == want, f"shard {i} (pairs {int(sh['first_pair'])}:{int(sh['last_pair'])}) was made with different " \
                            f"settings: {got} vs {want}"
    covered = sorted(p for sh in shards for p in range(int(sh["first_pair"]), int(sh["last_pair"])))
    assert len(covered) == len(set(covered)), "some pairs are in more than one shard"
    assert covered == list(range(lo, hi)), f"shards cover {len(covered)} pairs, expected pairs {lo}:{hi}"


def merge_shards(shards, n_samples):
    """phi, se_tot, se_mc and delta_var over all the shards' pairs: the same quantities compute_monte_carlo computes
    from all the sampled marginals at once."""
    shards = sorted(shards, key=lambda sh: int(sh["first_pair"]))
    phi_pairs = np.concatenate([sh["phi_pairs"] for sh in shards])
    mean_sq = np.concatenate([sh["mean_sq"] for sh in shards])
    var_within = np.concatenate([sh["var_within"] for sh in shards])
    n_pairs = len(phi_pairs)
    phi = phi_pairs.mean(0)
    return {"phi_pairs": phi_pairs, "phi": phi,
            "se_tot": phi_pairs.std(0, ddof=1) / np.sqrt(n_pairs) if n_pairs > 1 else None,
            "se_mc": np.sqrt(var_within.mean(0) / (n_pairs * n_samples)),
            "delta_var": np.maximum(mean_sq.mean(0) - phi ** 2, 0)}


def settings(a, players):
    """What every shard of one run must share: game, samples, seed, players."""
    import hashlib
    labels = "\n".join(p[0] for p in players)
    return {"game": a.game, "n_samples": a.n_samples, "seed": a.seed, "top_heads": a.top_heads if a.game == "restricted" else None,
            "n_players": len(players), "players_sha1": hashlib.sha1(labels.encode()).hexdigest()}


def run_shards(a, shard_dir):
    model = ioi.load_model(a.device)
    players, comps = players_for(model, a)
    data = ioi.get_data("validation")
    lo, hi = (int(v) for v in a.pairs.split(":"))
    print(f"{a.game} game: {len(players)} edge players; pairs {lo}:{hi} in shards of {a.shard_size}", flush=True)
    start = time.time()
    for c in range(lo, hi, a.shard_size):
        path = os.path.join(shard_dir, f"shard_{c:03d}.npz")
        if os.path.exists(path):
            print("exists, skipping:", path, flush=True)
            continue
        e = min(c + a.shard_size, hi)
        clean, corrupt = data.clean[c:e].to(a.device), data.corrupt[c:e].to(a.device)
        t0 = time.time()
        r = cf_shapley.compute_monte_carlo(
            model, clean, corrupt, True, n_samples=a.n_samples, pair_batch=a.shard_size, row_batch=a.row_batch,
            n_bootstrap=0, seed=a.seed + c, verbose=False, nte_fn=cf_shapley.logit_diff_nte_fn(data.io[c:e], data.s[c:e]),
            players=players, patcher_cls=cf_shapley.EdgeRowPatcher, player_chunk=a.player_chunk, draws="device")
        d = r["deltas"]                                                       # (pairs, samples, players)
        tmp = path + ".tmp.npz"
        np.savez(tmp, first_pair=c, last_pair=e, settings=json.dumps(settings(a, players)), **shard_summary(d),
                 v_all=np.full(e - c, r["v_all"]), n_passes=r["n_passes"], runtime_s=time.time() - t0)
        os.replace(tmp, path)
        done = e - lo
        print(f"  pairs {c}:{e} done in {time.time() - t0:.0f} s ({r['n_passes']} passes); "
              f"{done}/{hi - lo} pairs, about {(time.time() - start) / done * (hi - lo - done):.0f} s left", flush=True)


def combine(a, shard_dir):
    from methods.eap.eap import edge_list
    model = ioi.load_model("cpu")
    players, comps = players_for(model, a)
    shards = [np.load(f) for f in sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))]
    check_shards(shards, settings(a, players), *(int(v) for v in a.pairs.split(":")))
    merged = merge_shards(shards, a.n_samples)
    phi_pairs, phi = merged["phi_pairs"], merged["phi"]
    v_all = np.concatenate([sh["v_all"] for sh in sorted(shards, key=lambda sh: int(sh["first_pair"]))])
    n_pairs, m = len(phi_pairs), a.n_samples
    if a.n_bootstrap:
        rng = np.random.default_rng(a.seed)
        boot = np.stack([phi_pairs[rng.integers(0, n_pairs, n_pairs)].mean(0) for _ in range(a.n_bootstrap)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    else:
        lo = hi = None
    score = {tuple(p[1][:4]): (i, v) for i, (p, v) in enumerate(zip(players, phi))}
    edges = edge_list(model)
    stem = os.path.join(a.results_dir, f"cf_shapley_edges_{a.game}_m{m}" + (f"_top{a.top_heads}" if a.game == "restricted" else ""))
    res = {
        "method": "CF Shapley, edges as players (Monte Carlo, per-player Owen draws)", "game": a.game,
        "components": comps, "outcome": "logit difference IO - S at the last position; NTE = LD(clean) - LD(patched)",
        "n_pairs": n_pairs, "n_samples": m, "n_players": len(players),
        "n_passes": int(sum(int(s["n_passes"]) for s in shards)), "runtime_s": round(float(sum(float(s["runtime_s"]) for s in shards)), 1),
        "n_forward": int(sum(int(s["n_passes"]) for s in shards)), "n_backward": 0,
        "v_all": float(v_all.mean()), "sum_phi": float(phi.sum()),
        "edges": [[e.receiver, list(e.receiver_index), e.sender, list(e.sender_index), e.kind] for e in edges],
        "scores": [float(score[tuple(e[:4])][1]) if tuple(e[:4]) in score else 0.0 for e in edges],
        "is_player": [tuple(e[:4]) in score for e in edges],
        "player_labels": [p[0] for p in players], "phi": phi.tolist(), "phi_ci95": [lo.tolist(), hi.tolist()] if lo is not None else None,
        "se_tot": merged["se_tot"].tolist() if merged["se_tot"] is not None else None,
        "se_mc": merged["se_mc"].tolist(), "delta_var": merged["delta_var"].tolist(),
    }
    with open(stem + ".json", "w") as f:
        json.dump(res, f)
    np.save(stem + "_phi_pairs.npy", phi_pairs.astype(np.float32))
    order = np.argsort(-np.abs(phi))
    print(f"{a.game} game: {len(players)} players, {n_pairs} pairs, {m} samples; v(all) = {res['v_all']:.3f}, "
          f"sum phi = {res['sum_phi']:.3f}; {res['n_passes']} passes, {res['runtime_s']} s")
    for i in order[:20]:
        se = res["se_tot"][i] if res["se_tot"] else float("nan")
        print(f"  {players[i][0]:30s} phi {phi[i]: .4f}  (standard error over pairs {se:.4f})")
    print("wrote", stem + ".json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=("restricted", "full"), required=True)
    p.add_argument("--n-samples", type=int, default=10, help="Monte Carlo samples per edge per pair")
    p.add_argument("--pairs", default=f"0:{ioi.N_EXAMPLES}",
                   help="range of validation pairs: this process's share, or (with --combine) the range all shards must cover")
    p.add_argument("--shard-size", type=int, default=5, help="pairs per saved shard")
    p.add_argument("--candidates", default=os.path.join(HERE, "results", "cf_shapley_m100.json"),
                   help="whole-head CF Shapley run that picks the restricted game's heads")
    p.add_argument("--top-heads", type=int, default=40)
    p.add_argument("--device", default=ioi.default_device())
    p.add_argument("--row-batch", type=int, default=None, help="patched prompts per forward pass")
    p.add_argument("--player-chunk", type=int, default=None, help="edges whose groups are drawn together")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-bootstrap", type=int, default=0, help="bootstrap resamples for a 95%% interval (0: none)")
    p.add_argument("--combine", action="store_true", help="merge the shards into the final result files")
    p.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    a = p.parse_args()
    a.row_batch = a.row_batch or (1024 if a.device.startswith("cuda") else 64)
    name = f"{a.game}_m{a.n_samples}" + (f"_top{a.top_heads}" if a.game == "restricted" else "")
    shard_dir = os.path.join(a.results_dir, "cf_shapley_edges", name)
    os.makedirs(shard_dir, exist_ok=True)
    t.set_grad_enabled(False)
    combine(a, shard_dir) if a.combine else run_shards(a, shard_dir)


if __name__ == "__main__":
    main()
