"""T4 -- shortcut/path expansion.

``x -r-> y``  becomes  ``x -r_src-> f -r_tgt-> y`` with a fresh mediator ``f``.
Same fresh-node cost as reification but the mediator sits *on* the path rather
than dominating it, so path length changes without the fact node becoming a
sink. Separating T4 from T2 tells us whether degradation tracks path length or
the reified motif itself.
"""

from __future__ import annotations

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import Atom, SchemaRewrite, TranslatedQuery
from schema_shift.rewrites.reification import nested_relation_subset


class PathExpansion(SchemaRewrite):
    name = "T4_path_expansion"

    def __init__(self, seed: int = 0, fraction: float = 1.0, scope: str = "context",
                 expand_relations: list[int] | None = None) -> None:
        super().__init__(seed)
        assert scope in {"context", "all"}
        self.fraction = 1.0 if scope == "all" else fraction
        self.scope = scope
        self.expand_relations = expand_relations
        self.name = f"T4_path_{scope}_f{self.fraction:g}"

    def transform(self, kg: KG) -> SchemaView:
        S = (
            self.expand_relations
            if self.expand_relations is not None
            else nested_relation_subset(kg.num_relations, self.fraction, self.seed)
        )
        S_set = set(S)
        kept = [r for r in range(kg.num_relations) if r not in S_set]

        new_id = {r: i for i, r in enumerate(kept)}
        names = [f"rel_{r}" for r in kept]
        src_id, tgt_id = {}, {}
        for r in S:
            src_id[r] = len(names); names.append(f"role_src_{r}")
            tgt_id[r] = len(names); names.append(f"role_tgt_{r}")

        h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
        is_exp = torch.isin(r, torch.tensor(sorted(S_set))) if S else torch.zeros(len(r), dtype=torch.bool)

        keep_idx = (~is_exp).nonzero().flatten()
        remap = torch.full((kg.num_relations,), -1, dtype=torch.long)
        for a, b in new_id.items():
            remap[a] = b
        kept_triples = torch.stack([h[keep_idx], remap[r[keep_idx]], t[keep_idx]], dim=1)

        exp_idx = is_exp.nonzero().flatten()
        n_fresh = int(exp_idx.numel())
        f_ids = torch.arange(kg.num_nodes, kg.num_nodes + n_fresh, dtype=torch.long)
        rs = torch.tensor([src_id[int(x)] for x in r[exp_idx]], dtype=torch.long)
        rt = torch.tensor([tgt_id[int(x)] for x in r[exp_idx]], dtype=torch.long)
        exp_triples = torch.cat(
            [
                torch.stack([h[exp_idx], rs, f_ids], dim=1),
                torch.stack([f_ids, rt, t[exp_idx]], dim=1),
            ],
            dim=0,
        )

        dst_kg = KG(
            triples=torch.cat([kept_triples, exp_triples], dim=0),
            num_nodes=kg.num_nodes + n_fresh,
            num_relations=len(names),
            num_semantic_nodes=kg.num_semantic_nodes,
            relation_names=names,
            name=f"{kg.name}+{self.name}",
        )
        rel_map = RelationMap(direct=dict(new_id),
                              expanded={r_: [src_id[r_], tgt_id[r_]] for r_ in S})
        mani = self._manifest(kg, dst_kg, rel_map, scope=self.scope,
                              fraction=self.fraction, expanded_relations=sorted(S_set),
                              kept_relations=kept, num_expanded_facts=n_fresh)
        return SchemaView(dst_kg, mani)

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        if rel_map.is_direct(relation):
            return [(rel_map.direct[relation], invert)]
        rs, rt = rel_map.expanded[relation]
        if not invert:
            return [(rs, False), (rt, False)]
        return [(rt, True), (rs, True)]
