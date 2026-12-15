import os
import sys

# Make `benchmarks.ioi_gpt2_small`, `methods` and `evaluation` importable when pytest is run from anywhere.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
os.environ.setdefault("WANDB_MODE", "disabled")
