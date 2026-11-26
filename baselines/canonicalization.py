"""Canonicalization baselines -- the strongest argument against this whole project.

    "If the views are provably equivalent, just normalise them and run the model."

That objection has to be answered with a real implementation, not a strawman, so
this file provides three canonicalizers of decreasing omniscience:

``oracle``      given the rewrite manifest, invert it exactly. Upper bound.
``structural``  no manifest: detect the reified motif from graph structure alone
                (a node with no incoming base edges and exactly two outgoing ones
                under a consistent relation pair), collapse it back to one edge,
                and give the recovered relation a fresh id. This is what a
                deployment-time normaliser could actually do.
``partial``     structural, but only a fraction of the role-relation pairs are
                recognised; the rest stay reified. Models the realistic case
                where a schema is only partly documented.

The expected -- and scientifically important -- result is that ``structural``
does very well on a *uniformly* rewritten synthetic graph, because a fresh fact
node is trivially recognisable there. That is precisely why the benchmark must
also contain settings where it cannot win: mixed local encodings within one
graph, and real KGs whose event nodes are genuine entities rather than artefacts
of a rewrite. This file exists to measure where the boundary is, not to lose.
"""

from __future__ import annotations

from collections import defaultdict

import torch

from schema_shift.core.kg import KG


def _degree_tables(kg: KG):
    out_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)  # node -> [(rel, tail)]
    in_count: dict[int, int] = defaultdict(int)
    for h, r, t in kg.triples.tolist():
        out_edges[h].append((r, t))
        in_count[t] += 1
    return out_edges, in_count


def structural_canonicalize(kg: KG, recognised_pairs: set[tuple[int, int]] | None = None,
                            min_support: int = 2,
                            use_semantic_boundary: bool = False,
                            motifs: tuple[str, ...] = ("reification", "path"),
                            purity: float = 0.0) -> tuple[KG, dict]:
    """Collapse reified mediator motifs back to single edges, using structure only.

    A node ``f`` is treated as a mediator when it has no incoming edges and
    exactly two outgoing edges whose relation pair ``(a, b)`` is used the same
    way by at least ``min_support`` other nodes -- the support threshold is what
    stops a genuine two-fact entity from being collapsed by accident.

    ``use_semantic_boundary`` decides whether the normaliser is allowed to know
    which nodes are fresh. It must default to False: a deployed normaliser is
    handed a graph, not a manifest, and cannot tell a rewrite artefact from a
    genuine entity. An earlier version of this file had the boundary check
    unconditionally, which quietly made every canonicalization number an
    *oracle-assisted* one -- it could never mistake a real entity for a mediator
    because it was told where the real entities stopped. Setting the flag True
    reproduces that oracle for comparison; it is not the deployable baseline.
    """
    boundary = kg.num_semantic_nodes if use_semantic_boundary else 0
    out_edges, in_count = _degree_tables(kg)
    in_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)  # node -> [(rel, head)]
    for h, r, t in kg.triples.tolist():
        in_edges[t].append((r, h))

    # Two mediator motifs. "reification": f -a-> x, f -b-> y (in 0, out 2). "path":
    # x -a-> f -b-> y (in 1, out 1) -- the shape Freebase CVT expansion actually has.
    # A normaliser that knows only the first is blind to the second even though an
    # inverse-symmetrised model cannot tell them apart (Cor. 3.1). Motif tags are
    # kept in the pair key so the two families never share a recovered relation.
    pair_support: dict[tuple, int] = defaultdict(int)
    candidates: dict[int, tuple[tuple, int, int]] = {}
    for node, outs in out_edges.items():
        if node < boundary:
            continue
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

    accepted = {p for p, c in pair_support.items() if c >= min_support}
    # Relation-purity rule (blind). A relation that a rewrite created lives *only*
    # on the mediators it created, so undoing the rewrite removes every edge of
    # that relation; a genuine relation that merely happens to sit on some
    # mediator-shaped nodes also appears on ordinary nodes. Accept a key only if
    # at least ``purity`` of the edges of *both* its relations lie on that key's
    # candidate nodes. purity=0 disables the rule (the original baseline).
    if purity > 0 and accepted:
        rel_total: dict[int, int] = defaultdict(int)
        for r in kg.triples[:, 1].tolist():
            rel_total[r] += 1
        # Purity is measured over the union of accepted candidates *of the same
        # motif family*, not per key and not across families. Per key would reject
        # a role relation shared by every mediator (shared-subject reification);
        # across families a false-positive path key whose out-relation is a
        # reification relation would ride on the purity the reification mediators
        # earned for it (4k genuine DBpedia nodes under the MIXED schema).
        on_cand: dict[tuple[str, int], int] = defaultdict(int)
        for node, (key, _, _) in candidates.items():
            if key not in accepted:
                continue
            fam = key[0]
            if fam == "R":
                for r, _t in out_edges[node]:
                    on_cand[(fam, r)] += 1
            else:
                for r, _h in in_edges[node]:
                    on_cand[(fam, r)] += 1
                for r, _t in out_edges[node]:
                    on_cand[(fam, r)] += 1
        accepted = {key for key in accepted
                    if all(on_cand[(key[0], r)] >= purity * rel_total[r] for r in key[1:])}
    if recognised_pairs is not None:
        accepted &= recognised_pairs

    new_rel_of_pair: dict[tuple[int, int], int] = {}
    kept_rels = sorted({int(r) for r in kg.triples[:, 1].tolist()})
    drop_nodes = {n for n, (key, _, _) in candidates.items() if key in accepted}
    # every edge touching a collapsed mediator goes: for the reification motif the
    # mediator is the head of both edges, for the path motif it is the tail of one
    # and the head of the other -- checking only the head left path mediators in
    # the graph with a dangling incoming edge
    keep_rows = [(h, r, t) for h, r, t in kg.triples.tolist()
                 if h not in drop_nodes and t not in drop_nodes]

    recovered = []
    for node, (pair, t0, t1) in candidates.items():
        if pair not in accepted:
            continue
        if pair not in new_rel_of_pair:
            new_rel_of_pair[pair] = -(len(new_rel_of_pair) + 1)  # placeholder
        recovered.append((t0, new_rel_of_pair[pair], t1))

    # compact the relation vocabulary: surviving originals, then recovered ones
    surviving = sorted({r for _, r, _ in keep_rows})
    remap = {r: i for i, r in enumerate(surviving)}
    for pair, ph in sorted(new_rel_of_pair.items(), key=lambda kv: kv[1], reverse=True):
        remap[ph] = len(remap)
    rows = [(h, remap[r], t) for h, r, t in keep_rows] + \
           [(h, remap[r], t) for h, r, t in recovered]

    tri = torch.tensor(rows, dtype=torch.long) if rows else torch.zeros((0, 3), dtype=torch.long)
    # Renumber the surviving nodes so the semantic block keeps ids [0, num_semantic)
    # and any mediator we failed to collapse is packed compactly above it -- gaps
    # would silently inflate the candidate universe and change MRR.
    ns = kg.num_semantic_nodes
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
    out = KG(triples=tri, num_nodes=num_nodes,
             num_relations=len(remap), num_semantic_nodes=ns,
             relation_names=[f"canon_{i}" for i in range(len(remap))],
             name=f"{kg.name}+canon")
    report = {
        "candidate_mediators": len(candidates),
        "accepted_pairs": len(accepted),
        "collapsed_nodes": len(drop_nodes),
        "used_semantic_boundary": use_semantic_boundary,
        "purity": purity,
        "recovered_edges": len(recovered),
        "num_relations_before": kg.num_relations,
        "num_relations_after": len(remap),
        "nodes_before": kg.num_nodes,
        "nodes_after": out.num_nodes,
        "uncollapsed_mediators": out.num_fresh_nodes,
        "pair_to_relation": {"_".join(map(str, k)): remap[ph]
                             for k, ph in new_rel_of_pair.items()},
        # A normaliser trivially knows which relations it left alone, so it can
        # hand back their new ids. Recovering them by edge-set matching instead is
        # wrong: collapsing a mediator removes edges from whatever relations touched
        # it, so a relation the normaliser *kept* no longer matches its old edge set
        # and looks destroyed. On ConceptNet100k that made 1197 of 1200 evaluation
        # queries appear unanswerable when only 1.8% of edges had actually moved.
        "kept_relation_map": {int(old_r): int(remap[old_r]) for old_r in surviving},
    }
    return out, report


def partial_canonicalize(kg: KG, recognised_fraction: float, seed: int = 0,
                         min_support: int = 2,
                         use_semantic_boundary: bool = False,
                         purity: float = 0.0) -> tuple[KG, dict]:
    """Structural canonicalization that only recognises a fraction of the motifs."""
    _, probe = structural_canonicalize(kg, min_support=min_support,
                                       use_semantic_boundary=use_semantic_boundary, purity=purity)
    pairs = sorted((k.split("_")[0], int(k.split("_")[1]), int(k.split("_")[2]))
                   for k in probe["pair_to_relation"])
    g = torch.Generator(); g.manual_seed(seed)
    k = int(round(recognised_fraction * len(pairs)))
    keep = {pairs[i] for i in torch.randperm(len(pairs), generator=g)[:k].tolist()}
    out, rep = structural_canonicalize(kg, recognised_pairs=keep, min_support=min_support,
                                       use_semantic_boundary=use_semantic_boundary, purity=purity)
    rep["recognised_fraction"] = recognised_fraction
    rep["recognised_pairs"] = len(keep)
    rep["total_pairs"] = len(pairs)
    return out, rep


def shortcut_augment(kg: KG, min_support: int = 2) -> tuple[KG, dict]:
    """Non-destructive normalisation: ADD the collapsed edge, keep the mediator.

    Structural canonicalization deletes the mediator and its two edges. That is
    exactly right when the node is a rewrite artefact and exactly wrong when it is
    a genuine entity -- and a deployed system cannot tell which. Experiment 12
    showed the destructive version is roughly neutral on untouched graphs only
    because its damage and its densification cancel.

    This variant adds a shortcut edge ``(x, r_ab, y)`` for every detected motif
    ``x <-a- f -b-> y`` under a fresh composed relation ``r_ab``, and removes
    nothing. On a rewritten graph the model sees the direct encoding it prefers;
    on an untouched graph nothing it relied on is gone. The mediator survives, so
    the same rule can be applied again (composition) without having destroyed
    the evidence the second pass needs.
    """
    out_edges, in_count = _degree_tables(kg)
    pair_support: dict[tuple[int, int], int] = defaultdict(int)
    candidates: dict[int, tuple[tuple[int, int], int, int]] = {}
    for node, outs in out_edges.items():
        if in_count.get(node, 0) or len(outs) != 2:
            continue
        (r0, t0), (r1, t1) = sorted(outs)
        if r0 == r1:
            continue
        pair_support[(r0, r1)] += 1
        candidates[node] = ((r0, r1), t0, t1)
    accepted = {p for p, c in pair_support.items() if c >= min_support}
    new_rel: dict[tuple[int, int], int] = {}
    names = list(kg.relation_names)
    extra = []
    for _node, (pair, t0, t1) in candidates.items():
        if pair not in accepted:
            continue
        if pair not in new_rel:
            new_rel[pair] = len(names)
            names.append(f"shortcut_{pair[0]}_{pair[1]}")
        extra.append((t0, new_rel[pair], t1))
    tri = kg.triples
    if extra:
        tri = torch.cat([tri, torch.tensor(extra, dtype=torch.long)], dim=0)
    out = KG(triples=tri, num_nodes=kg.num_nodes, num_relations=len(names),
             num_semantic_nodes=kg.num_semantic_nodes, relation_names=names,
             name=f"{kg.name}+shortcut")
    return out, {"candidate_mediators": len(candidates), "accepted_pairs": len(accepted),
                 "shortcuts_added": len(extra), "num_relations_after": len(names),
                 # relation ids are untouched, so the kept map is the identity
                 "kept_relation_map": {r: r for r in range(kg.num_relations)}}
