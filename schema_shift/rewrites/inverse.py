"""T1 -- relation inversion. Also a *control*, and provably so.

For any KGFM that (a) symmetrically augments the graph with an inverse relation
for every relation and (b) holds no per-relation parameters, the map
``r -> r^-1`` is an automorphism of the augmented relation-interaction graph.
Verified in ULTRA (``ultra/tasks.py``: "expect the graph is already with inverse
edges"; ``datasets.py``: ``num_relations * 2``) and stated in FLOCK App. I.
Head prediction ``r^-1(?, h)`` *is* how those models already implement tail
prediction under the inverse relation, so T1 reduces to the same computation.

We therefore expect ~zero drift here, and treat any nonzero drift as a harness bug.
``fraction < 1`` inverts a random subset of relations, which is a no-op for the
same reason and additionally produces a mixed-direction graph.
"""

from __future__ import annotations

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import Atom, SchemaRewrite, TranslatedQuery


class RelationInversion(SchemaRewrite):
    name = "T1_inverse"

    def __init__(self, seed: int = 0, fraction: float = 1.0) -> None:
        super().__init__(seed)
        self.fraction = fraction

    def transform(self, kg: KG) -> SchemaView:
        g = self._generator()
        n_inv = int(round(self.fraction * kg.num_relations))
        inverted = torch.zeros(kg.num_relations, dtype=torch.bool)
        if n_inv:
            inverted[torch.randperm(kg.num_relations, generator=g)[:n_inv]] = True

        triples = kg.triples.clone()
        sel = inverted[triples[:, 1]]
        triples[sel] = triples[sel][:, [2, 1, 0]]  # (h,r,t) -> (t,r,h)

        names = [
            f"rel_{i}_inv" if bool(inverted[i]) else f"rel_{i}"
            for i in range(kg.num_relations)
        ]
        dst_kg = KG(
            triples=triples,
            num_nodes=kg.num_nodes,
            num_relations=kg.num_relations,
            num_semantic_nodes=kg.num_semantic_nodes,
            relation_names=names,
            name=f"{kg.name}+{self.name}",
        )
        rel_map = RelationMap(direct={i: i for i in range(kg.num_relations)})
        mani = self._manifest(kg, dst_kg, rel_map,
                              fraction=self.fraction,
                              inverted_relations=inverted.nonzero().flatten().tolist())
        return SchemaView(dst_kg, mani)

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        flip = relation in set(self._inverted_cache)
        return [(rel_map.direct[relation], invert ^ flip)]

    # populated by the pipeline right after transform(); kept explicit so a
    # translator can never silently use the wrong manifest
    _inverted_cache: list[int] = []

    def bind_manifest(self, view: SchemaView) -> "RelationInversion":
        self._inverted_cache = view.manifest.extra["inverted_relations"]
        return self
