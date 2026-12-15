import os
import sys

# Make `benchmarks.tracrbench`, `methods` and `evaluation` importable when pytest is run from anywhere.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
os.environ.setdefault("WANDB_MODE", "disabled")

import absl.logging  # noqa: E402

absl.logging.set_verbosity("error")
