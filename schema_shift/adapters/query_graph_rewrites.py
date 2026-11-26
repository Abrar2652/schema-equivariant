"""Schema rewrites for ULTRA's *logical-query* graphs (UltraQuery setting).

The query datasets store a graph whose relation space already contains inverses in
the interleaved convention: base relation ``b`` is type ``2b`` (forward) and ``2b+1``
(inverse). Logical queries reference these ids directly inside their postfix opcodes,
so a rewrite that renumbered the surviving relations would silently change every
query. These rewrites therefore **pad rather than compact**: relations that are not
rewritten keep their ids, rewritten ids are left dead, and new role relations are
appended above the original vocabulary. Queries need no translation at all.

Fresh mediator nodes are appended above the original entity block, so predictions can
be sliced back to ``[0, num_semantic)`` exactly as in the simple-query harness.
"""
from __future__ import annotations
import torch
from torch_geometric.data import Data


def _pairs(edge_index, edge_type):
    """Forward edges only (even types), as (h, base, t)."""
    fwd = edge_type % 2 == 0
    return edge_index[0][fwd], (edge_type[fwd] // 2), edge_index[1][fwd]


def _assemble(h, b, t, num_nodes, num_base, extra=None):
    """Build a Data in the interleaved convention from forward triples."""
    if extra is not None:
        h = torch.cat([h, extra[0]]); b = torch.cat([b, extra[1]]); t = torch.cat([t, extra[2]])
    ei = torch.stack([torch.cat([h, t]), torch.cat([t, h])], dim=0)
    et = torch.cat([b * 2, b * 2 + 1])
    return Data(edge_index=ei, edge_type=et, num_nodes=num_nodes, num_relations=num_base * 2)


def reify(data, pool_base: set[int], seed: int = 0, num_semantic: int | None = None):
    """Context-only reification: every fact of a relation in ``pool_base`` becomes a
    fresh mediator node with two role edges (mediator: in-degree 0, out-degree 2)."""
    h, b, t = _pairs(data.edge_index, data.edge_type)
    ns = data.num_nodes if num_semantic is None else num_semantic
    pool = torch.tensor(sorted(pool_base), dtype=torch.long, device=b.device)
    hit = torch.isin(b, pool)
    keep_h, keep_b, keep_t = h[~hit], b[~hit], t[~hit]
    rh, rb, rt = h[hit], b[hit], t[hit]
    n_med = int(hit.sum())
    med = torch.arange(ns, ns + n_med, dtype=torch.long)
    # relation-specific roles: base r -> (subject role, object role) appended in order
    base_of_role = {int(r): i for i, r in enumerate(sorted(pool_base))}
    num_base = int(data.num_relations) // 2
    role_s = torch.tensor([num_base + 2 * base_of_role[int(r)] for r in rb], dtype=torch.long)
    role_o = torch.tensor([num_base + 2 * base_of_role[int(r)] + 1 for r in rb], dtype=torch.long)
    extra = (torch.cat([med, med]), torch.cat([role_s, role_o]), torch.cat([rh, rt]))
    new_base = num_base + 2 * len(pool_base)
    out = _assemble(keep_h, keep_b, keep_t, ns + n_med, new_base, extra)
    return out, {"mediators": n_med, "rewritten_facts": int(hit.sum()),
                 "kept_facts": int((~hit).sum()), "num_relations": new_base * 2}


def delete(data, pool_base: set[int], seed: int = 0, num_semantic: int | None = None):
    """Floor: the same facts removed outright (the evidence is simply gone)."""
    h, b, t = _pairs(data.edge_index, data.edge_type)
    ns = data.num_nodes if num_semantic is None else num_semantic
    pool = torch.tensor(sorted(pool_base), dtype=torch.long, device=b.device)
    hit = torch.isin(b, pool)
    out = _assemble(h[~hit], b[~hit], t[~hit], ns, int(data.num_relations) // 2)
    return out, {"deleted_facts": int(hit.sum()), "kept_facts": int((~hit).sum())}


def matched_noise(data, pool_base: set[int], seed: int = 0, num_semantic: int | None = None):
    """Floor: mediators of the same shape and count, but wired to random entities,
    so any gain over this is semantics rather than node inflation."""
    h, b, t = _pairs(data.edge_index, data.edge_type)
    ns = data.num_nodes if num_semantic is None else num_semantic
    pool = torch.tensor(sorted(pool_base), dtype=torch.long, device=b.device)
    hit = torch.isin(b, pool)
    keep_h, keep_b, keep_t = h[~hit], b[~hit], t[~hit]
    rb = b[hit]; n_med = int(hit.sum())
    g = torch.Generator().manual_seed(seed)
    rh = torch.randint(0, ns, (n_med,), generator=g)
    rt = torch.randint(0, ns, (n_med,), generator=g)
    med = torch.arange(ns, ns + n_med, dtype=torch.long)
    base_of_role = {int(r): i for i, r in enumerate(sorted(pool_base))}
    num_base = int(data.num_relations) // 2
    role_s = torch.tensor([num_base + 2 * base_of_role[int(r)] for r in rb], dtype=torch.long)
    role_o = torch.tensor([num_base + 2 * base_of_role[int(r)] + 1 for r in rb], dtype=torch.long)
    extra = (torch.cat([med, med]), torch.cat([role_s, role_o]), torch.cat([rh, rt]))
    out = _assemble(keep_h, keep_b, keep_t, ns + n_med, num_base + 2 * len(pool_base), extra)
    return out, {"mediators": n_med, "randomised": True}
