"""Evidence-deletion floor control.

The context-rewrite design caps how large a schema effect can possibly be: if the
rewritten relations only contribute a little to the answer in the first place,
re-encoding them cannot cost much. So the honest denominator is not the original
MRR, it is how much the model loses when that evidence is **removed entirely**.

``EvidenceDeletion`` deletes the pool relations rather than re-encoding them,
giving the floor. With it we can report

    Evidence Utilisation Loss (EUL) = (MRR_original - MRR_rewritten)
                                    / (MRR_original - MRR_deleted)

i.e. what fraction of the usable information in those facts the model fails to
recover once they are written down a different way. EUL near 1 means a lossless
re-encoding was, to this model, as good as deleting the facts.
"""

from __future__ import annotations

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import SchemaRewrite


class EvidenceDeletion(SchemaRewrite):
    """Drop every edge of the given relations. NOT answer-preserving -- a floor."""

    name = "ABL_delete_evidence"

    def __init__(self, seed: int = 0, delete_relations: list[int] | None = None) -> None:
        super().__init__(seed)
        self.delete_relations = delete_relations or []
        self.name = f"ABL_delete_{len(self.delete_relations)}rel"

    def transform(self, kg: KG) -> SchemaView:
        drop = set(self.delete_relations)
        kept = [r for r in range(kg.num_relations) if r not in drop]
        new_id = {r: i for i, r in enumerate(kept)}
        mask = ~torch.isin(kg.triples[:, 1], torch.tensor(sorted(drop))) if drop \
            else torch.ones(len(kg.triples), dtype=torch.bool)
        remap = torch.full((kg.num_relations,), -1, dtype=torch.long)
        for a, b in new_id.items():
            remap[a] = b
        tri = kg.triples[mask].clone()
        tri[:, 1] = remap[tri[:, 1]]
        dst = KG(triples=tri, num_nodes=kg.num_nodes, num_relations=len(kept),
                 num_semantic_nodes=kg.num_semantic_nodes,
                 relation_names=[f"rel_{r}" for r in kept],
                 name=f"{kg.name}+{self.name}")
        rel_map = RelationMap(direct=dict(new_id))
        return SchemaView(dst, self._manifest(kg, dst, rel_map,
                                              deleted_relations=sorted(drop),
                                              deleted_edges=int((~mask).sum())))

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        return [(rel_map.direct[relation], invert)]


class MatchedStructureNoise(SchemaRewrite):
    """Delete the pool relations, then add back structurally identical *noise*.

    The control that decides how to read the reification result. It produces a
    graph with exactly the same node count, edge count, relation count and
    fact-node degree profile as the reified view, but each fresh fact node is
    wired to two **uniformly random** semantic entities, so it carries none of
    the deleted information.

    Three outcomes, three different papers:

    * reified > noise   -> the model extracts *some* value from the re-encoding;
      the gap to the original is the part it fails to recover.
    * reified == noise  -> the model extracts *nothing*; a lossless re-encoding
      is worth exactly as much as random structure of the same shape.
    * reified < noise   -> the re-encoding is an active distractor: the model
      would have been better off with noise.
    """

    name = "ABL_matched_noise"

    def __init__(self, seed: int = 0, delete_relations: list[int] | None = None,
                 role_mode: str = "relation_specific") -> None:
        super().__init__(seed)
        self.delete_relations = delete_relations or []
        self.role_mode = role_mode
        self.name = f"ABL_matched_noise_{len(self.delete_relations)}rel"

    def transform(self, kg: KG) -> SchemaView:
        drop = set(self.delete_relations)
        kept = [r for r in range(kg.num_relations) if r not in drop]
        new_id = {r: i for i, r in enumerate(kept)}
        names = [f"rel_{r}" for r in kept]

        is_drop = torch.isin(kg.triples[:, 1], torch.tensor(sorted(drop))) if drop \
            else torch.zeros(len(kg.triples), dtype=torch.bool)
        remap = torch.full((kg.num_relations,), -1, dtype=torch.long)
        for a, b in new_id.items():
            remap[a] = b
        keep_tri = kg.triples[~is_drop].clone()
        keep_tri[:, 1] = remap[keep_tri[:, 1]]

        # one role-relation pair per deleted relation, matching the reified view
        role0, role1 = {}, {}
        shared = None
        if self.role_mode == "shared_subject" and drop:
            shared = len(names); names.append("role_subject")
        for r in sorted(drop):
            if self.role_mode == "relation_specific":
                role0[r] = len(names); names.append(f"role_arg0_{r}")
            else:
                role0[r] = shared
            role1[r] = len(names); names.append(f"role_arg1_{r}")

        n_fresh = int(is_drop.sum())
        g = self._generator()
        f_ids = torch.arange(kg.num_nodes, kg.num_nodes + n_fresh, dtype=torch.long)
        rel_of = kg.triples[is_drop][:, 1]
        r0 = torch.tensor([role0[int(x)] for x in rel_of], dtype=torch.long)
        r1 = torch.tensor([role1[int(x)] for x in rel_of], dtype=torch.long)
        rand_h = torch.randint(0, kg.num_semantic_nodes, (n_fresh,), generator=g)
        rand_t = torch.randint(0, kg.num_semantic_nodes, (n_fresh,), generator=g)
        noise = torch.cat([torch.stack([f_ids, r0, rand_h], dim=1),
                           torch.stack([f_ids, r1, rand_t], dim=1)], dim=0)

        dst = KG(triples=torch.cat([keep_tri, noise], dim=0),
                 num_nodes=kg.num_nodes + n_fresh, num_relations=len(names),
                 num_semantic_nodes=kg.num_semantic_nodes, relation_names=names,
                 name=f"{kg.name}+{self.name}")
        rel_map = RelationMap(direct=dict(new_id))
        return SchemaView(dst, self._manifest(kg, dst, rel_map,
                                              deleted_relations=sorted(drop),
                                              noise_facts=n_fresh))

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        return [(rel_map.direct[relation], invert)]
