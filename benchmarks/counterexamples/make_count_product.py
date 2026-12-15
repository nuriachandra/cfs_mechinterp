"""A*B Counterexample program using `make_count_product`: (# of "a" tokens) * (# of "b" tokens), at every position.
When A=0 and B=0, Noising Activation Patching should fail to identify any effect of either A or B on outcome 

Compiled structure (Tracr paper App. D.2, tracr/compiler/lib.py:331, tracr/rasp/rasp.py:226):
  Attn 1  two heads, one per SelectorWidth (count_a, count_b); each writes 1/(1 + count)
  MLP 1   both SelectorWidth MLPs in parallel: 1/(1 + count) -> one-hot count in {0..MAX_SEQ_LEN}
  Attn 2  no-op
  MLP 2   categorical SequenceMap n_a * n_b: a lookup table with one hidden neuron per (n_a, n_b) pair
"""
from tracr.compiler import lib
from tracr.rasp import rasp

# TracrBench's VOCAB is {0..9}, so this program needs its own settings. BOS and exactness match TracrBench.
VOCAB = {"a", "b", "c", "d"}
MAX_SEQ_LEN = 5
COMPILE_KWARGS = dict(vocab=VOCAB, max_seq_len=MAX_SEQ_LEN, compiler_bos="BOS", mlp_exactness=1000)


def make_count_product() -> rasp.SOp:
    """Returns n_a * n_b, the product of the counts of "a" and "b" in the input, at every position.

    Example usage:
      count_product = make_count_product()
      count_product(["a", "b", "a", "c"])
      >> [2, 2, 2, 2]
    """
    n_a = lib.make_count(rasp.tokens, "a")  # SelectorWidth, named "count_a"
    n_b = lib.make_count(rasp.tokens, "b")  # SelectorWidth, named "count_b"
    return (n_a * n_b).named("count_product")  # categorical SequenceMap


PROGRAM = make_count_product
