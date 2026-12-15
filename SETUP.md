# Setting up on another machine (e.g. a Linux GPU server)

```bash
git clone <this repo's URL> causal_mech_interp
cd causal_mech_interp
bash environment/setup_server.sh                     # conda env "interpbench", CUDA 12.1 PyTorch
#   CUDA_TAG=cu118 bash environment/setup_server.sh  # if the server's NVIDIA driver is older (check: nvidia-smi)
conda activate interpbench
WANDB_MODE=disabled python -m pytest -q methods/cf_shapley/tests benchmarks/ioi_gpt2_small/tests
```

What the script installs:
- Python 3.10, PyTorch 2.3.1 built for CUDA, and every other package at the version used on the Mac
  (`environment/requirements.txt`).
- ACDC, auto-circuit, tracr and iit at the exact git commits used on the Mac (`environment/requirements-git.txt`).
- InterpBench's `circuits-benchmark` at commit 220791e, cloned into `third_party/InterpBench/circuits-benchmark`
  (not stored in this repo).

Not stored in the repo, downloaded again when first needed: HuggingFace models (`benchmarks/interpbench/hf_cache/`)
and TracrBench's upstream files (`benchmarks/tracrbench/upstream_cache/`, via `fetch_programs.py`).

The IOI scripts (`benchmarks/ioi_gpt2_small/`) use the GPU automatically (`cuda`, else Apple `mps`, else `cpu`);
pass `--device` to override. Long runs keep going after you log out if started with `nohup ... &` or inside `tmux`.
