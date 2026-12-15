"""IOI on GPT-2 small, shared by every method run on this benchmark: the model, ACDC's prompts and corrupted prompts,
Wang et al.'s 26-head circuit. The outcome is the logit difference IO - S at the last position
(cf_shapley.logit_diff_nte_fn(data.io, data.s)).

The prompts and circuit come from the installed `acdc` package (Conmy et al. 2023), so they are exactly ACDC's.
"""
import re
from dataclasses import dataclass

import torch as t
from acdc.ioi.ioi_dataset import IOIDataset
from acdc.ioi.utils import IOI_CIRCUIT
from transformer_lens import HookedTransformer

N_EXAMPLES = 100        # prompts per split; ACDC's IOI value (notebooks/roc_plot_generator.py)

# Wang et al.'s circuit by class, as component labels (L{layer}H{head}); 26 heads.
GROUND_TRUTH = {cls: [f"L{layer}H{head}" for layer, head in heads] for cls, heads in IOI_CIRCUIT.items()}


def ground_truth_heads() -> set:
    return {label for labels in GROUND_TRUTH.values() for label in labels}


def qkv_ground_truth(model) -> set:
    """Labels L{l}H{h}.q/.k/.v of the head inputs that Wang et al.'s circuit routes information through, as ACDC
    encodes it: every input with a true edge from the embedding or from another circuit head (74 of 432; all of a
    circuit head's q, k, v except the induction heads' q)."""
    from acdc.ioi.utils import get_ioi_true_edges
    labels = set()
    for (child, child_idx, parent, _), present in get_ioi_true_edges(model).items():
        m = re.fullmatch(r"blocks\.(\d+)\.hook_([qkv])_input", child)
        if present and m and (parent == "blocks.0.hook_resid_pre" or parent.endswith("attn.hook_result")):
            labels.add(f"L{m[1]}H{child_idx[2]}.{m[2]}")
    return labels


def default_device() -> str:
    """The fastest available device: an NVIDIA GPU, then Apple's GPU, then the CPU."""
    if t.cuda.is_available():
        return "cuda"
    return "mps" if t.backends.mps.is_available() else "cpu"


def load_model(device="cpu") -> HookedTransformer:
    """GPT-2 small, with each head's output exposed at blocks.L.attn.hook_result (needed to patch single heads)."""
    model = HookedTransformer.from_pretrained("gpt2", device=device)
    model.set_use_attn_result(True)
    model.eval()
    return model


@dataclass
class IOIData:
    clean: t.Tensor         # (N, 15) tokens of the IOI prompts, without the answer
    corrupt: t.Tensor       # (N, 15) the same prompts with IO, S1 and S2 replaced by three random names
    io: t.Tensor            # (N,) token id of each prompt's indirect object, the correct answer
    s: t.Tensor             # (N,) token id of each prompt's subject, the wrong answer


def get_data(split="validation", num_examples=N_EXAMPLES) -> IOIData:
    """ACDC's IOI data, built as in get_all_ioi_things (acdc/ioi/utils.py) without loading a model: 2 * num_examples
    prompts from one template, the first half for discovery ("validation"), the second half for "test"."""
    ds = IOIDataset(prompt_type="ABBA", N=num_examples * 2, nb_templates=1, seed=0)
    abc = (ds.gen_flipped_prompts(("IO", "RAND"), seed=1)
           .gen_flipped_prompts(("S", "RAND"), seed=2)
           .gen_flipped_prompts(("S1", "RAND"), seed=3))
    seq_len = ds.toks.shape[1]
    assert seq_len == 16, seq_len
    io = ds.toks.long()[:, seq_len - 1]                 # the last token of each prompt is the answer, IO
    assert t.equal(io, t.as_tensor(ds.io_tokenIDs, dtype=t.long))
    rows = slice(0, num_examples) if split == "validation" else slice(num_examples, 2 * num_examples)
    return IOIData(clean=ds.toks.long()[rows, :seq_len - 1], corrupt=abc.toks.long()[rows, :seq_len - 1],
                   io=io[rows], s=t.as_tensor(ds.s_tokenIDs, dtype=t.long)[rows])

