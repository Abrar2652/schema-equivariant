"""Pure-torch replacement for ULTRA-family ``generalized_rspmm`` (sm_75 safe).

The shipped CUDA kernel raises "illegal memory access" on RTX 8000 (sm_75) for
every ULTRA-derived codebase (ULTRA, MOTIF, TRIX share it). ULTRA is patched in
place (third_party/ultra/ultra/layers.py, SE-PATCH); MOTIF and TRIX are patched
by swapping this function into their ``rspmm`` module at import time
(:func:`patch_rspmm_module`). Semantics follow the kernel exactly:

    out[edge_index[0]] (+)= edge_weight * mul(relation[edge_type], input[edge_index[1]])

with ``sum`` in {add, min, max} and ``mul`` in {mul, add}. The chunk is sized in
elements (see the ULTRA patch for why sizing in edges is a trap).
"""
from __future__ import annotations
import os
import torch


def generalized_rspmm_chunked(edge_index, edge_type, edge_weight, relation, input, sum="add", mul="mul"):
    width = max(int(input.shape[-1]), 1)
    budget = int(os.environ.get("SE_RSPMM_ELEMS", str(1 << 25)))
    chunk = int(os.environ.get("SE_RSPMM_CHUNK", "0")) or max(budget // width, 1)
    num_edges = edge_index.shape[1]
    if sum == "add":
        out = torch.zeros_like(input)
    elif sum == "max":
        out = torch.full_like(input, float("-inf"))
    elif sum == "min":
        out = torch.full_like(input, float("inf"))
    else:
        raise ValueError(f"unsupported sum={sum}")
    for start in range(0, num_edges, chunk):
        sl = slice(start, min(start + chunk, num_edges))
        rel = relation.index_select(-2, edge_type[sl]) if relation.dim() == 3 else relation.index_select(0, edge_type[sl])
        src = input.index_select(-2, edge_index[1, sl]) if input.dim() == 3 else input.index_select(0, edge_index[1, sl])
        msg = rel * src if mul == "mul" else rel + src
        w = edge_weight[sl]
        msg = msg * (w.view(1, -1, 1) if msg.dim() == 3 else w.unsqueeze(-1))
        idx = edge_index[0, sl]
        if sum == "add":
            out.index_add_(-2, idx, msg)
        else:
            out.index_reduce_(-2, idx, msg, "amax" if sum == "max" else "amin")
    if sum != "add":
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)  # isolated nodes: kernel gives 0
    return out


def patch_rspmm_module(module):
    """Replace ``module.generalized_rspmm`` with the chunked implementation (idempotent)."""
    if getattr(module, "_se_patched", False):
        return module
    module.generalized_rspmm = generalized_rspmm_chunked
    module._se_patched = True
    return module
