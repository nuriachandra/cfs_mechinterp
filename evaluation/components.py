"""Benchmark-agnostic naming of TransformerLens components as circuit-discovery players: L{layer}H{head} / MLP{layer}.

Every benchmark adapter reports ground truth in these labels, every method's output (CF Shapley players, ACDC
circuits) is mapped to them, and evaluation/metrics.py scores node sets in them.
"""
import re


def component_of(node_name: str):
    """Map a TransformerLens hook / circuit node name to a player label (L{l}H{h} / MLP{l}), or None for
    embeddings and the residual stream."""
    m = re.fullmatch(r"blocks\.(\d+)\.(?:attn\.)?hook_(?:result|q|k|v|q_input|k_input|v_input)\[(\d+)\]", node_name)
    if m:
        return f"L{m[1]}H{m[2]}"
    m = re.fullmatch(r"blocks\.(\d+)\.hook_mlp_(?:in|out)", node_name)
    if m:
        return f"MLP{m[1]}"
    assert re.fullmatch(r"hook_(?:pos_)?embed|blocks\.\d+\.hook_resid_(?:pre|post)", node_name), node_name
    return None


def head_input_of(node_name: str):
    """Map a head's query / key / value input node (blocks.L.hook_q_input[h], ...) to L{l}H{h}.q / .k / .v, or None
    for any other node. For scoring at the level of single head inputs; component_of gives the whole head."""
    m = re.fullmatch(r"blocks\.(\d+)\.hook_([qkv])_input\[(\d+)\]", node_name)
    return f"L{m[1]}H{m[3]}.{m[2]}" if m else None


def circuit_components(circuit) -> set:
    """Node set of a circuits_benchmark Circuit (e.g. ACDC's final_circuit.pkl)."""
    return {c for e in circuit.edges for node in e if (c := component_of(str(node))) is not None}


def all_components(n_layers: int, n_heads: int) -> list:
    """Every head and MLP in forward order (the same order as methods/cf_shapley get_players)."""
    return [lab for layer in range(n_layers)
            for lab in [f"L{layer}H{h}" for h in range(n_heads)] + [f"MLP{layer}"]]
