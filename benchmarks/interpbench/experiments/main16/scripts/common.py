"""Shared helpers for the main-16 experiment. The methods live in methods/, the InterpBench adapter and
per-case runners in benchmarks/interpbench/; this file only wires paths."""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../experiments/main16
BENCH = os.path.dirname(os.path.dirname(HERE))                      # benchmarks/interpbench
ROOT = os.path.dirname(os.path.dirname(BENCH))                      # repo root
PILOT_DIR = os.path.join(BENCH, "experiments", "pilot_cases_3_13")
sys.path.insert(0, ROOT)

from benchmarks.interpbench import interpbench as ib  # noqa: E402
from benchmarks.interpbench.interpbench import CASES, HF_CACHE, load_case  # noqa: E402,F401
from methods.cf_shapley import cf_shapley  # noqa: E402,F401

PILOT = {"3", "13"}  # ACDC for these comes from the pilot; CF Shapley case 3 too (65,536 pairs, --pairing all)


def load_hf(case_id: str):
    return ib.load_hf_case(case_id, HF_CACHE)


def player_labels(model):
    return [label for label, _, _ in cf_shapley.get_players(model)]


def gt_nodes(edges):
    return ib.gt_components(edges)


def cf_shapley_json_path(case):
    if case == "3":
        return os.path.join(PILOT_DIR, "cf_shapley", "node_game_case3.json")
    return os.path.join(HERE, "results", "cf_shapley", f"case{case}.json")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
