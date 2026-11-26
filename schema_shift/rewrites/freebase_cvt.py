"""Freebase CVT expansion -- a real, ground-truth dual encoding of the same knowledge.

Every synthetic rewrite in this repo invites the same objection: *your rewrites are
artificial, so a normaliser recognises them and your benchmark is a toy.*
Experiment 7 showed that objection has teeth. This rewrite answers it with data
rather than argument.

Freebase modelled n-ary facts through **compound value type (CVT) mediator
nodes**: a TV appearance is not an edge from programme to actor, it is a node
carrying the programme, the actor, the character and the season. FB15k-237 was
built by *collapsing* those mediators into single relations whose names keep the
join visible as a dot:

    /tv/tv_program/regular_cast./tv/regular_tv_appearance/actor
    ^-- property into the CVT      ^-- property out of the CVT

**144 of FB15k-237's 237 relations (61%) are collapsed CVT paths.** Expanding them
does not invent a schema: it restores the encoding Freebase actually used, and the
collapsed form is the one the benchmark ships. So both views are real, both are
attested, and neither is ours.

Two consequences that no synthetic rewrite can give us:

* the mediator nodes are **genuine Freebase entities**, not artefacts, so a
  structural canonicalizer that collapses them is destroying real modelling rather
  than undoing our rewrite;
* ULTRA and FLOCK are both pretrained on FB15k-237 *in the collapsed form*, so a
  drop on the expanded form is a failure on data the model has already seen,
  written the way its source actually wrote it. That is not zero-shot and must be
  labelled as such -- it is a stronger statement, not a weaker one.
"""

from __future__ import annotations

from pathlib import Path

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import SchemaRewrite


def load_relation_names(raw_dir: str | Path) -> list[str]:
    """Read FB15k-237's ``relations.dict`` (id<TAB>name), ordered by id."""
    rows = []
    for line in Path(raw_dir, "relations.dict").read_text().splitlines():
        if not line.strip():
            continue
        i, name = line.split("\t")
        rows.append((int(i), name))
    return [n for _, n in sorted(rows)]


def split_cvt(name: str) -> tuple[str, str] | None:
    """``/a/b/c./d/e/f`` -> (``/a/b/c``, ``/d/e/f``); None if not a collapsed path."""
    if "." not in name:
        return None
    head, _, tail = name.partition(".")
    if not head.startswith("/") or not tail.startswith("/"):
        return None
    return head, tail


class FreebaseCVTExpansion(SchemaRewrite):
    """Expand collapsed CVT relations back into mediator-node form.

    ``(h, p1.p2, t)`` becomes ``(h, p1, m)`` and ``(m, p2, t)`` for a fresh
    mediator ``m`` -- one per fact, which is how Freebase mediators work for the
    compound relations in question (each performance, nomination or roster entry
    is its own CVT node).

    ``expand_relations`` restricts the expansion to a subset of the collapsed
    relations, so this composes with the K-fold protocol: query relations are left
    collapsed and the background is expanded.
    """

    name = "REAL_freebase_cvt"

    def __init__(self, relation_names: list[str], seed: int = 0,
                 expand_relations: list[int] | None = None) -> None:
        super().__init__(seed)
        self.relation_names = relation_names
        self.collapsed = {i: split_cvt(n) for i, n in enumerate(relation_names)}
        self.collapsed = {i: v for i, v in self.collapsed.items() if v is not None}
        self.expand_relations = expand_relations

    def expandable(self) -> list[int]:
        return sorted(self.collapsed)

    def transform(self, kg: KG) -> SchemaView:
        target = (sorted(set(self.expand_relations) & set(self.collapsed))
                  if self.expand_relations is not None else sorted(self.collapsed))
        kept = [r for r in range(kg.num_relations) if r not in set(target)]

        new_id = {r: i for i, r in enumerate(kept)}
        names = [self.relation_names[r] for r in kept]
        # Freebase properties are shared across collapsed relations, so give each
        # distinct property one id -- that sharing is part of the real encoding and
        # dropping it would make the expanded view easier than Freebase actually is.
        prop_id: dict[str, int] = {}
        for r in target:
            for prop in self.collapsed[r]:
                if prop not in prop_id:
                    prop_id[prop] = len(names)
                    names.append(prop)

        h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
        is_exp = torch.isin(r, torch.tensor(target)) if target \
            else torch.zeros(len(r), dtype=torch.bool)

        remap = torch.full((kg.num_relations,), -1, dtype=torch.long)
        for a, b in new_id.items():
            remap[a] = b
        keep_idx = (~is_exp).nonzero().flatten()
        kept_triples = torch.stack([h[keep_idx], remap[r[keep_idx]], t[keep_idx]], dim=1)

        exp_idx = is_exp.nonzero().flatten()
        n_med = int(exp_idx.numel())
        m_ids = torch.arange(kg.num_nodes, kg.num_nodes + n_med, dtype=torch.long)
        p1 = torch.tensor([prop_id[self.collapsed[int(x)][0]] for x in r[exp_idx]],
                          dtype=torch.long)
        p2 = torch.tensor([prop_id[self.collapsed[int(x)][1]] for x in r[exp_idx]],
                          dtype=torch.long)
        exp_triples = torch.cat([
            torch.stack([h[exp_idx], p1, m_ids], dim=1),
            torch.stack([m_ids, p2, t[exp_idx]], dim=1)], dim=0)

        dst = KG(triples=torch.cat([kept_triples, exp_triples], dim=0),
                 num_nodes=kg.num_nodes + n_med, num_relations=len(names),
                 num_semantic_nodes=kg.num_semantic_nodes, relation_names=names,
                 name=f"{kg.name}+{self.name}")
        rel_map = RelationMap(
            direct=dict(new_id),
            expanded={r_: [prop_id[self.collapsed[r_][0]], prop_id[self.collapsed[r_][1]]]
                      for r_ in target})
        mani = self._manifest(kg, dst, rel_map, expanded_relations=target,
                              num_mediators=n_med,
                              num_distinct_properties=len(prop_id),
                              num_collapsed_available=len(self.collapsed))
        return SchemaView(dst, mani)

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        if rel_map.is_direct(relation):
            return [(rel_map.direct[relation], invert)]
        a, b = rel_map.expanded[relation]
        if not invert:
            return [(a, False), (b, False)]
        return [(b, True), (a, True)]
