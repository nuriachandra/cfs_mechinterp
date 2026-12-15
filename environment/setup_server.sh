#!/usr/bin/env bash
# Set up this repo on a Linux machine with an NVIDIA GPU: a conda env matching the Mac environment, a CUDA build
# of PyTorch 2.3.1, and InterpBench's circuits-benchmark at the commit we use. Run from the repo root:
#   bash environment/setup_server.sh            (CUDA 12.1 wheels by default)
#   CUDA_TAG=cu118 bash environment/setup_server.sh   (for an older driver)
set -euo pipefail
ENV_NAME=${ENV_NAME:-interpbench}
CUDA_TAG=${CUDA_TAG:-cu121}
ROOT=$(cd "$(dirname "$0")/.." && pwd)

# 1. Python 3.10 environment.
if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -y -n "$ENV_NAME" python=3.10
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"
python -m pip install --upgrade pip

# 2. PyTorch with CUDA, same version as on the Mac.
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

# 3. pygraphviz (imported by ACDC and circuits-benchmark for drawing) needs the graphviz C library; pip cannot build
#    it without graphviz's headers, so install a prebuilt copy from conda-forge first.
conda install -y -c conda-forge graphviz pygraphviz=1.13

# 4. Everything else, pinned.
python -m pip install -r "$ROOT/environment/requirements.txt"
# ACDC, auto-circuit, tracr and iit at fixed commits, without their own dependency pins (already covered above).
python -m pip install --no-deps -r "$ROOT/environment/requirements-git.txt"

# 5. InterpBench's circuits-benchmark (used by the InterpBench and TracrBench ACDC runs), editable, pinned.
CB="$ROOT/third_party/InterpBench/circuits-benchmark"
if [ ! -d "$CB" ]; then
    git clone https://github.com/FlyingPumba/circuits-benchmark.git "$CB"
fi
git -C "$CB" checkout 220791e4a9cd29957ed5edfa445e7c09152d7298
python -m pip install --no-deps -e "$CB"

# 6. Check the install.
python - <<'PY'
import torch, transformer_lens, acdc, auto_circuit, circuits_benchmark
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
print("transformer_lens", transformer_lens.__version__ if hasattr(transformer_lens, "__version__") else "ok")
PY
echo "Setup done. Quick test:  WANDB_MODE=disabled python -m pytest -q methods/cf_shapley/tests benchmarks/ioi_gpt2_small/tests"
