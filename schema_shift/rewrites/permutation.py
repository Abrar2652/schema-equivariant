"""T0 -- relation-vocabulary permutation. A *control*, not a phenomenon.

Modern KGFMs (ULTRA, TRIX, MOTIF, FLOCK) hold no per-relation parameters and
build relation representations from the relation-interaction graph, so a global
renaming of relations is exactly invariant for them. If T0 moves a model's
predictions, our harness is broken -- that is the whole point of running it.
"""

from __future__ import annotations

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import Atom, SchemaRewrite, TranslatedQuery


class RelationPermutation(SchemaRewrite):
    name = "T0_permutation"

    def transform(self, kg: KG) -> SchemaView:
        perm = torch.randperm(kg.num_relations, generator=self._generator())
        triples = kg.triples.clone()
        triples[:, 1] = perm[triples[:, 1]]

        names = [""] * kg.num_relations
        for src, dst in enumerate(perm.tolist()):
            # fresh, uninformative names: the permutation must not be readable
            # off the relation label (plan rule: no rewrite metadata to the model)
            names[dst] = f"rel_{dst}"

        dst_kg = KG(
            triples=triples,
            num_nodes=kg.num_nodes,
            num_relations=kg.num_relations,
            num_semantic_nodes=kg.num_semantic_nodes,
            relation_names=names,
            name=f"{kg.name}+{self.name}",
        )
        rel_map = RelationMap(direct={i: int(perm[i]) for i in range(kg.num_relations)})
        return SchemaView(dst_kg, self._manifest(kg, dst_kg, rel_map))

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        return [(rel_map.direct[relation], invert)]
