"""Faithfulness of a circuit on IOI: run each clean prompt with only the circuit's components left as they are and
every other head input (q, k, v) and MLP switched to its value on the paired corrupt prompt (resample ablation).

A circuit is a set of labels: whole heads (L{l}H{h}, meaning its q, k and v), single head inputs (L{l}H{h}.q / .k / .v)
and MLPs (MLP{l}). Works for any method's circuit, so ACDC, CF Shapley and Wang et al.'s circuit are scored alike.
"""
import torch as t

from methods.cf_shapley import cf_shapley


def last_position_kl(clean_logits, patched_logits):
    """KL(full model || circuit) of the next-token distribution at the last position, per prompt."""
    p, q = clean_logits[:, -1].log_softmax(-1), patched_logits[:, -1].log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1)


class CircuitEvaluator:
    """Logit difference and KL to the full model of any circuit, on fixed (clean, corrupt) prompt pairs."""

    def __init__(self, model, clean, corrupt, io, s, row_batch=256):
        self.players = cf_shapley.get_qkv_players(model)
        self.labels = [label for label, _, _ in self.players]
        self.n_pairs, self.row_batch = len(clean), row_batch

        def both(patched, clean_out, pair_index):
            rows = pair_index.cpu()
            ld = cf_shapley.logit_diff(patched, io[rows].to(patched.device), s[rows].to(patched.device))
            return t.stack([ld, last_position_kl(clean_out, patched)], -1)

        self.patcher = cf_shapley.RowPatcher(model, self.players, clean, corrupt, both)
        self.full_ld = cf_shapley.logit_diff(self.patcher.clean_out, io.to(clean.device), s.to(clean.device)).cpu()

    def kept_mask(self, circuit):
        """Bool mask over q/k/v and MLP players: True = kept (not ablated)."""
        unknown = {c for c in circuit if c not in self.labels and f"{c}.q" not in self.labels}
        assert not unknown, f"unknown components: {sorted(unknown)[:5]}"
        return t.tensor([lab in circuit or lab.split(".")[0] in circuit for lab in self.labels])

    def evaluate(self, circuit):
        """Mean logit difference and mean KL to the full model of the circuit on these prompts. size: number of
        circuit members as given; n_kept: q/k/v inputs and MLPs kept."""
        ablate = ~self.kept_mask(set(circuit))
        out = []
        with t.inference_mode():
            for r in range(0, self.n_pairs, self.row_batch):
                rows = t.arange(r, min(r + self.row_batch, self.n_pairs))
                out.append(self.patcher.values(rows, ablate[None].expand(len(rows), -1)).cpu().double())
        out = t.cat(out)
        return {"logit_diff": float(out[:, 0].mean()), "kl": float(out[:, 1].mean()),
                "size": len(set(circuit)), "n_kept": int((~ablate).sum())}

    def summary(self, circuit):
        """evaluate(), plus the logit difference as a fraction between everything ablated (0) and the full model (1)."""
        r = self.evaluate(circuit)
        if not hasattr(self, "_floor"):
            self._floor = self.evaluate(set())["logit_diff"]
        r["ld_recovered"] = (r["logit_diff"] - self._floor) / (float(self.full_ld.mean()) - self._floor)
        return r
