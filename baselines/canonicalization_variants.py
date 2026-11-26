"""Instrumented re-statement of the structural normalizer, with alternative purity rules.

The reference implementation (baselines/canonicalization.py::structural_canonicalize)
is left untouched. This module re-states it so that

* variant "A" is the reference algorithm, decision for decision (checked by
  graph-fingerprint equality against the reference function in the tests and the recovery audit);
* variant "B" computes the purity numerator over ALL structurally eligible
  candidates of the motif family and applies support only to acceptance;
* variant "C" is A with purity indexed by the relation's position at the mediator
  (incoming path role vs outgoing role) instead of pooled per motif family;
* every key gets an auditable row: support, per-role totals, included edges,
  purity, decision and reason.

Nothing here receives introduced-node labels, original relation ids or a manifest.
"""
from __future__ import annotations

from collections import defaultdict

import torch

from schema_shift.core.kg import KG

VARIANTS = ("A", "B", "C")


def decide_keys(kg: KG, min_support: int = 2, purity: float = 0.0,
                motifs: tuple[str, ...] = ("reification", "path"), variant: str = "A"):
    """Return (candidates, accepted, key_rows). Detection + support + purity only."""
    assert variant in VARIANTS
    tri = kg.triples.tolist()
    out_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    in_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for h, r, t in tri:
        out_edges[h].append((r, t))
        in_edges[t].append((r, h))

    pair_support: dict[tuple, int] = defaultdict(int)
    candidates: dict[int, tuple[tuple, int, int]] = {}
    for node, outs in out_edges.items():   # same iteration order as the reference code
        ins = in_edges.get(node, [])
        if "reification" in motifs and not ins and len(outs) == 2:
            (r0, t0), (r1, t1) = sorted(outs)
            if r0 == r1:
                continue
            key = ("R", r0, r1)
            pair_support[key] += 1
            candidates[node] = (key, t0, t1)
        elif "path" in motifs and len(ins) == 1 and len(outs) == 1:
            (ra, x), = ins
            (rb, y), = outs
            key = ("P", ra, rb)
            pair_support[key] += 1
            candidates[node] = (key, x, y)

    supported = {p for p, c in pair_support.items() if c >= min_support}
    rel_total: dict[int, int] = defaultdict(int)
    for _, r, _ in tri:
        rel_total[r] += 1
    # edges of relation r that sit on candidate nodes, per motif family. Position
    # (incoming vs outgoing path role) is NOT distinguished: both pool into (fam, r).
    # Variant C indexes purity by the POSITION of the relation relative to the mediator
    # (incoming path role vs outgoing role), i.e. it counts an edge for a role only when
    # its mediator-side endpoint is a candidate that uses the relation in that position.
    on_cand: dict[tuple, int] = defaultdict(int)
    for node, (key, _, _) in candidates.items():
        if variant in ("A", "C") and key not in supported:
            continue
        fam = key[0]
        if fam == "R":
            for r, _t in out_edges[node]:
                on_cand[(fam, r) if variant != "C" else (fam, "out", r)] += 1
        else:
            for r, _h in in_edges[node]:
                on_cand[(fam, r) if variant != "C" else (fam, "in", r)] += 1
            for r, _t in out_edges[node]:
                on_cand[(fam, r) if variant != "C" else (fam, "out", r)] += 1

    accepted, rows = set(), []
    for key, sup in pair_support.items():
        fam = key[0]
        roles = []
        for j, r in enumerate(key[1:]):
            if variant == "C":
                pos = "in" if (fam == "P" and j == 0) else "out"
                inc, tot = on_cand[(fam, pos, r)], rel_total[r]
            else:
                inc, tot = on_cand[(fam, r)], rel_total[r]
            roles.append({"rel": r, "total_edges": tot, "included_edges": inc,
                          "purity": inc / tot if tot else float("nan")})
        ok_sup = sup >= min_support
        ok_pur = purity <= 0 or all(x["included_edges"] >= purity * x["total_edges"] for x in roles)
        if ok_sup and ok_pur:
            accepted.add(key); reason = "accepted"
        elif not ok_sup:
            reason = "support"
        else:
            bad = [x["rel"] for x in roles if x["included_edges"] < purity * x["total_edges"]]
            reason = "purity:" + "+".join(map(str, bad))
        rows.append({"key": key, "family": fam, "support": sup, "supported": ok_sup,
                     "roles": roles, "accepted": ok_sup and ok_pur, "reason": reason})
    return candidates, accepted, rows


def collapse(kg: KG, candidates, accepted) -> tuple[KG, dict]:
    """Simultaneous collapse, relation compaction and node packing, as in the reference."""
    drop_nodes = {n for n, (key, _, _) in candidates.items() if key in accepted}
    keep_rows = [(h, r, t) for h, r, t in kg.triples.tolist()
                 if h not in drop_nodes and t not in drop_nodes]
    new_rel_of_pair: dict[tuple, int] = {}
    recovered = []
    for node, (pair, t0, t1) in candidates.items():
        if pair not in accepted:
            continue
        if pair not in new_rel_of_pair:
            new_rel_of_pair[pair] = -(len(new_rel_of_pair) + 1)
        recovered.append((t0, new_rel_of_pair[pair], t1))
    surviving = sorted({r for _, r, _ in keep_rows})
    remap = {r: i for i, r in enumerate(surviving)}
    for pair, ph in sorted(new_rel_of_pair.items(), key=lambda kv: kv[1], reverse=True):
        remap[ph] = len(remap)
    rows = [(h, remap[r], t) for h, r, t in keep_rows] + [(h, remap[r], t) for h, r, t in recovered]
    tri = torch.tensor(rows, dtype=torch.long) if rows else torch.zeros((0, 3), dtype=torch.long)
    ns = kg.num_semantic_nodes
    node_remap = {}
    if len(tri):
        leftover = sorted({int(x) for x in torch.cat([tri[:, 0], tri[:, 2]]).tolist() if x >= ns})
        node_remap = {old: ns + i for i, old in enumerate(leftover)}
        if node_remap:
            lut = torch.arange(kg.num_nodes, dtype=torch.long)
            for o, n in node_remap.items():
                lut[o] = n
            tri = torch.stack([lut[tri[:, 0]], tri[:, 1], lut[tri[:, 2]]], dim=1)
        num_nodes = ns + len(leftover)
    else:
        num_nodes = ns
    out = KG(triples=tri, num_nodes=num_nodes, num_relations=len(remap), num_semantic_nodes=ns,
             relation_names=[f"canon_{i}" for i in range(len(remap))], name=f"{kg.name}+canon")
    # recovered edges whose endpoint is itself a dropped node (adjacent accepted mediators)
    dangling = sum(1 for (a, _, b) in recovered if a in drop_nodes or b in drop_nodes)
    report = {
        "candidate_mediators": len(candidates), "accepted_pairs": len(accepted),
        "collapsed_nodes": len(drop_nodes), "recovered_edges": len(recovered),
        "recovered_edges_on_dropped_nodes": dangling,
        "nodes_before": kg.num_nodes, "nodes_after": out.num_nodes,
        "uncollapsed_mediators": out.num_fresh_nodes,
        "pair_to_relation": {k: remap[ph] for k, ph in new_rel_of_pair.items()},
        "kept_relation_map": {int(o): int(remap[o]) for o in surviving},
        "dropped_nodes": drop_nodes, "node_remap": node_remap,
    }
    return out, report


def canonicalize_variant(kg: KG, min_support: int = 2, purity: float = 0.0,
                     motifs: tuple[str, ...] = ("reification", "path"),
                     variant: str = "A") -> tuple[KG, dict]:
    cands, accepted, rows = decide_keys(kg, min_support, purity, motifs, variant)
    out, rep = collapse(kg, cands, accepted)
    rep.update({"variant": variant, "min_support": min_support, "purity": purity, "key_rows": rows})
    return out, rep


def fixed_point_variant(kg: KG, min_support: int = 2, purity: float = 0.0, variant: str = "A",
                    max_iter: int = 6, stop_yield: float = 0.0):
    """Iteration exactly as exp13.canon_fixed_point, plus per-pass records.

    Returns (final kg, per-pass reports, stop_reason). stop_reason is one of
    'converged' (a pass collapsed nothing), 'yield' (low-yield pass discarded),
    'cap' (max_iter passes all collapsed something).
    """
    cur, passes, reps, prev, reason = kg, 0, [], None, "cap"
    while passes < max_iter:
        nxt, rep = canonicalize_variant(cur, min_support, purity, variant=variant)
        passes += 1
        rep["pass"] = passes
        if rep["collapsed_nodes"] == 0:
            rep["applied"] = True; reps.append(rep); reason = "converged"; break
        if stop_yield > 0 and prev is not None and rep["collapsed_nodes"] < stop_yield * prev:
            rep["applied"] = False; reps.append(rep); reason = "yield"; break
        rep["applied"] = True; reps.append(rep)
        prev = rep["collapsed_nodes"]
        cur = nxt
    return cur, reps, reason
