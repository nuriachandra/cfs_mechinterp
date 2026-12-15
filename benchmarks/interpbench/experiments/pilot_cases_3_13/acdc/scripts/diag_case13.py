#!/usr/bin/env python
"""Single-edge resample-ablation diagnostics for case 13 (read-only; does not run ACDC).
Patches one edge at a time from the clean run with corrupted activations and reports
KL(clean || patched) over the output positions used by ACDC (not_first_seq)."""
import os
import torch as t
from circuits_benchmark.utils import project_paths
# HF cache shared with the rest of the benchmark: benchmarks/interpbench/hf_cache
project_paths.get_default_output_dir = lambda: os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 4))
from auto_circuit.utils.tensor_ops import multibatch_kl_div
from circuits_benchmark.utils.get_cases import get_cases
from circuits_benchmark.utils.ll_model_loader.interp_bench_model_loader import InterpBenchModelLoader

case = get_cases(indices=["13"])[0]
_, model = InterpBenchModelLoader(case).load_ll_model_and_correspondence(device="cpu", output_dir=None)
model.eval(); model.set_use_hook_mlp_in(True)
cfg = model.cfg
print(f"n_layers={cfg.n_layers} n_heads={cfg.n_heads} d_model={cfg.d_model} d_mlp={cfg.d_mlp} act={cfg.act_fn}")
with t.no_grad():
    clean = case.get_clean_data(max_samples=1000).get_inputs()
    corr = case.get_corrupted_data(max_samples=1000).get_inputs()
    log_clean, c_cache = model.run_with_cache(clean)
    _, x_cache = model.run_with_cache(corr)
    target = t.log_softmax(log_clean[:, 1:], dim=-1)
    M0 = "blocks.0.hook_mlp_out"; M1 = "blocks.1.hook_mlp_out"
    d0 = x_cache[M0] - c_cache[M0]; d1 = x_cache[M1] - c_cache[M1]
    hooks = {
        "no patch": [],
        "GT edge mlp0->resid_post": [("blocks.1.hook_resid_post", lambda v, hook: v + d0)],
        "non-GT edge mlp0->mlp1": [("blocks.1.hook_mlp_in", lambda v, hook: v + d0)],
        "non-GT edge mlp1->resid_post": [("blocks.1.hook_resid_post", lambda v, hook: v + d1)],
        "mlp1 node resample (whole out)": [(M1, lambda v, hook: x_cache[M1])],
    }
    for name, fh in hooks.items():
        out = model.run_with_hooks(clean, fwd_hooks=fh)
        kl = multibatch_kl_div(t.log_softmax(out[:, 1:], dim=-1), target).item()
        acc = (out[:, 1:].argmax(-1) == log_clean[:, 1:].argmax(-1)).float().mean().item()
        print(f"{name:34s} KL={kl:10.5f}  agree_with_clean_argmax={acc:.4f}")

    # Why the direct edge has no effect: size of the mlp0 delta and its image under the unembedding.
    print("||d0|| mean per token:", d0.norm(dim=-1).mean().item())
    print("||unembed(d0)|| mean per token:", (d0 @ model.W_U).norm(dim=-1).mean().item())
    print("||d1|| mean per token:", d1.norm(dim=-1).mean().item())
    print("||unembed(d1)|| mean per token:", (d1 @ model.W_U).norm(dim=-1).mean().item())
    print("normalization_type:", cfg.normalization_type)
    hl = case.get_hl_model()
    print("tracr HL n_layers:", hl.cfg.n_layers, "n_heads:", hl.cfg.n_heads)
