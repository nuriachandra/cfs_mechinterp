"""InterpBench adapter: models, inputs and ground-truth circuits for each case.

Models and ground-truth circuits come from HuggingFace (cybershiptrooper/InterpBench, `edges.pkl`). Only the
input sequences come from the repo's case classes (third_party/InterpBench); their task labels are never used.
"""
import importlib
import os
import pickle

import torch as t
from huggingface_hub import hf_hub_download
from transformer_lens import HookedTransformer, HookedTransformerConfig

# Node naming is shared by all benchmarks; re-exported here so ib.component_of / ib.circuit_components keep working.
from evaluation.components import circuit_components, component_of  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
HF_REPO = "cybershiptrooper/InterpBench"
HF_CACHE = os.path.join(HERE, "hf_cache")  # shared by every method and experiment on this benchmark

# The 16 main SIIT models.
CASES = ["3", "4", "8", "11", "13", "18", "19", "20", "21", "26", "29", "33", "34", "35", "36", "37"]
# ACDC threshold grid used by the InterpBench authors
# (origin/cybershiptrooper/new_experiments:experiments/commands/circuit_discovery_config.py).
ACDC_THRESHOLDS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.025, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 10.0, 20.0, 50.0, 100.0]


class NoCodeUnpickler(pickle.Unpickler):
    """edges.pkl holds only tuples of strings, so refuse anything that would import code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_hf_case(case_id: str, cache_dir: str = HF_CACHE):
    """(HookedTransformer, ground-truth edges) for one case, from HuggingFace."""
    def get(filename):
        return hf_hub_download(HF_REPO, subfolder=case_id, filename=filename, cache_dir=cache_dir)

    cfg = pickle.load(open(get("ll_model_cfg.pkl"), "rb"))
    if isinstance(cfg, dict):
        cfg = HookedTransformerConfig.from_dict(cfg)
    cfg.device = "cpu"
    model = HookedTransformer(cfg)
    model.load_state_dict(t.load(get("ll_model.pth"), map_location="cpu", weights_only=True))
    model.eval()
    model.requires_grad_(False)
    assert model.cfg.use_attn_result, "per-head patching needs hook_result"

    edges = NoCodeUnpickler(open(get("edges.pkl"), "rb")).load()
    return model, edges


def gt_components(edges) -> set:
    """Ground-truth node set: components touched by any edge in edges.pkl."""
    return {c for edge in edges for c in map(component_of, edge) if c is not None}


def load_case(case_id: str):
    """The repo's case class (used only for its input sequences and metadata)."""
    mod = importlib.import_module(f"circuits_benchmark.benchmark.cases.case_{case_id}")
    return getattr(mod, f"Case{case_id}")()


def get_inputs(case_id: str, n_samples: int = 1000, pairing: str = "index"):
    """(clean, corrupted) token batches. pairing='all' takes every clean x corrupted combination."""
    case = load_case(case_id)
    clean = case.get_clean_data(max_samples=n_samples).get_inputs()
    corrupt = case.get_corrupted_data(max_samples=n_samples).get_inputs()
    if pairing == "all":
        clean, corrupt = clean.repeat_interleave(len(corrupt), 0), corrupt.repeat(len(clean), 1)
    return case, clean, corrupt
