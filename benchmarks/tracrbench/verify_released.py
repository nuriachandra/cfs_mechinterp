#!/usr/bin/env python
"""Compare our compiled models with the transformers released with the paper (dataset/<name>/tl_model.pt).

Needs network once (files are cached in upstream_cache/). Not needed to use the benchmark; it documents that the
benchmark's models are the paper's models (TRACRBENCH.md, section 5).

The released tl_model.pt files are whole pickled HookedTransformer objects, so torch.load would execute whatever
code the pickle names. We never unpickle them normally: SafeUnpickler maps every global to an inert stub and only
rebuilds tensors, which is enough to read the weights.

For every benchmark program, reports
  weights_identical   max |ours - released| over all weights except W_U, or why it cannot be compared
  acc_ours            accuracy of our model on the paper's 1,000 test pairs (eval_data.json test_lists)
  acc_released        accuracy of the released weights with our (projected) W_U
  acc_released_eye    accuracy of the released weights with the released W_U = eye(d_model, d_vocab_out)
Usage: verify_released.py [names...]   -> prints a table, writes upstream_cache/released_check.json
"""
import collections
import json
import math
import os
import pickle
import sys
import zipfile

import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import absl.logging  # noqa: E402

absl.logging.set_verbosity("error")
from benchmarks.tracrbench import tracrbench as tb  # noqa: E402
from benchmarks.tracrbench.fetch_programs import CACHE, EVAL_DATA, fetch  # noqa: E402
from circuits_benchmark.transformers.hooked_tracr_transformer import HookedTracrTransformer  # noqa: E402


# ------------------------------------------------------------------------ reading a pickled module without code
class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__["state"] = state


_STORAGE_DTYPES = {"FloatStorage": t.float32, "DoubleStorage": t.float64, "LongStorage": t.int64,
                   "IntStorage": t.int32, "BoolStorage": t.bool, "HalfStorage": t.float16}


def _rebuild_tensor(storage, offset, size, stride, *args):
    return t.as_strided(storage, size, stride, offset).clone()


class SafeUnpickler(pickle.Unpickler):
    """Rebuilds tensors and OrderedDicts; every other global becomes _Stub (no code from the file is run)."""

    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return lambda data, requires_grad, hooks: data
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("copyreg", "_reconstructor"):
            return lambda cls, base, state: _Stub()
        if module == "torch" and name in _STORAGE_DTYPES:
            return name
        return _Stub

    def persistent_load(self, pid):
        _, storage_type, key, _location, _numel = pid
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        return t.frombuffer(bytearray(raw), dtype=_STORAGE_DTYPES[storage_type])


def released_state_dict(path: str) -> dict:
    """Parameters and buffers of a torch.save()'d nn.Module, read without importing anything it references."""
    zf = zipfile.ZipFile(path)
    pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
    root = SafeUnpickler(zf.open(pkl), zf, pkl.rsplit("/", 1)[0]).load()
    sd = {}

    def walk(obj, prefix):
        state = obj.__dict__.get("state") if isinstance(obj, _Stub) else None
        if not isinstance(state, dict):
            return
        for group in ("_parameters", "_buffers"):
            sd.update({prefix + k: v for k, v in state.get(group, {}).items() if v is not None})
        for k, sub in state.get("_modules", {}).items():
            walk(sub, f"{prefix}{k}.")

    walk(root, "")
    return sd


# ------------------------------------------------------------------------------------------------- comparison
def accuracy(model, tests) -> float:
    outs = tb.run_on_sequences(model, [x["input"] for x in tests])
    return sum(tb.outputs_match(o, x["output"]) for o, x in zip(outs, tests)) / len(tests)


def check(name: str, tests) -> dict:
    case = tb.load_case(name)
    ours = case.model.state_dict()
    theirs = released_state_dict(fetch(f"dataset/{name}/tl_model.pt"))
    keys = [k for k in theirs if k in ours and theirs[k].is_floating_point() and not k.startswith("unembed")]
    row = {"name": name, "acc_ours": accuracy(case.model, tests)}
    if any(theirs[k].shape != ours[k].shape for k in keys):
        row["weights_identical"] = (f"different shapes, e.g. W_E {tuple(theirs['embed.W_E'].shape)} "
                                    f"vs ours {tuple(ours['embed.W_E'].shape)}")
        return row
    row["weights_identical"] = max(float((theirs[k] - ours[k]).abs().max()) for k in keys)
    released = HookedTracrTransformer.from_hooked_tracr_transformer(case.model)
    released.load_state_dict({k: theirs[k] for k in keys}, strict=False)
    row["acc_released"] = accuracy(released, tests)
    if theirs["unembed.W_U"].shape == ours["unembed.W_U"].shape:
        released.load_state_dict({"unembed.W_U": theirs["unembed.W_U"]}, strict=False)
        row["acc_released_eye"] = accuracy(released, tests)
    else:
        row["acc_released_eye"] = f"W_U shape {tuple(theirs['unembed.W_U'].shape)} cannot decode"
    return row


def main():
    names = sys.argv[1:] or tb.CASES
    data = json.load(open(fetch(EVAL_DATA)))
    rows = []
    for name in names:
        tests = [x for x in data[name]["test_lists"] if len(x["input"]) <= tb.MAX_SEQ_LEN]
        rows.append(check(name, tests))
        r = rows[-1]
        print(f"{name:38s} weights={r['weights_identical']!s:28.28s} acc_ours={r['acc_ours']:.3f} "
              f"acc_released={r.get('acc_released', '-')!s:5.5s} acc_released_eye={r.get('acc_released_eye', '-')!s:.5}",
              flush=True)
    out = os.path.join(CACHE, "released_check.json")
    json.dump(rows, open(out, "w"), indent=1)
    same = [r for r in rows if r["weights_identical"] == 0]
    print(f"\n{len(same)}/{len(rows)} identical weights (except W_U); "
          f"{sum(r['acc_ours'] == 1 for r in rows)}/{len(rows)} of our models pass all test pairs; "
          f"{sum(isinstance(r.get('acc_released_eye'), float) and r['acc_released_eye'] == 1 for r in rows)}"
          f"/{len(rows)} released models pass with the released W_U. Wrote {out}")
    assert not [r for r in rows if not math.isfinite(r["acc_ours"])]


if __name__ == "__main__":
    main()
