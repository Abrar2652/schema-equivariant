"""Reification rewrites: the actual object of study.

Unlike T0/T1 these are **not** graph isomorphisms and not node/relation
permutations. Reification maps a KG in ``K_{n,m}`` to one in
``K_{n+|E_S|, ...}`` -- it leaves the space on which ULTRA's and FLOCK's
invariance is even *defined*, which is precisely why node-relation equivariance
says nothing about it.

Two scopes, and the distinction matters more than anything else in this file:

``scope="context"``
    Reify every edge of a chosen relation subset ``S``; leave all other
    relations as plain edges. Evaluation queries are drawn **only** from
    relations outside ``S``. The query stays a 1-hop link prediction, the answer
    universe is unchanged, the number of unobserved atoms is unchanged, and the
    filtered set is unchanged -- *only the encoding of the background evidence
    changes*. This is the primary diagnostic: it isolates schema nuisance from
    inference burden, so "you changed query difficulty, not schema" and
    "reification adds candidates so MRR must fall" both stop applying.

``scope="all"``
    Reify everything, including the query relation. The source atom then
    compiles to a 2-hop existential query and needs a CLQA evaluator
    (UltraQuery). Strictly harder in inference burden, so it must always be
    reported against a view-specific-trained reference.

Role encodings:

``relation_specific`` (T2)  ``f -arg0_r-> h``,   ``f -arg1_r-> t``
``shared_subject``   (T3')  ``f -subject-> h``,  ``f -obj_r-> t``
    T3' demotes the *shared* half of the pattern only, separating "roles became
    generic" from "the predicate became a node" (full T3, which needs a
    conjunctive query with two anchors, is handled separately).
"""

from __future__ import annotations

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import Atom, SchemaRewrite, TranslatedQuery


def nested_relation_subset(num_relations: int, fraction: float, seed: int) -> list[int]:
    """Deterministic *nested* subsets: subset(0.25) subset(0.5) subset(0.75).

    Nesting matters because it lets every point of a coverage sweep be evaluated
    on one identical query set (the atoms whose relation is outside the largest
    subset), which keeps the comparison exactly paired.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    order = torch.randperm(num_relations, generator=g).tolist()
    k = int(round(fraction * num_relations))
    return sorted(order[:k])


class Reification(SchemaRewrite):
    name = "T2_reification"

    def __init__(
        self,
        seed: int = 0,
        fraction: float = 1.0,
        scope: str = "context",
        role_mode: str = "relation_specific",
        reify_relations: list[int] | None = None,
    ) -> None:
        super().__init__(seed)
        assert scope in {"context", "all"}
        assert role_mode in {"relation_specific", "shared_subject"}
        self.fraction = 1.0 if scope == "all" else fraction
        self.scope = scope
        self.role_mode = role_mode
        self.reify_relations = reify_relations
        self.name = f"T2_reif_{role_mode}_{scope}_f{self.fraction:g}"

    # -- transform ---------------------------------------------------------

    def transform(self, kg: KG) -> SchemaView:
        S = (
            self.reify_relations
            if self.reify_relations is not None
            else nested_relation_subset(kg.num_relations, self.fraction, self.seed)
        )
        S_set = set(S)
        kept = [r for r in range(kg.num_relations) if r not in S_set]

        # compact target vocabulary: kept relations first, then the role relations
        new_id: dict[int, int] = {r: i for i, r in enumerate(kept)}
        names = [f"rel_{r}" for r in kept]
        role0: dict[int, int] = {}
        role1: dict[int, int] = {}

        shared_subject_id = None
        if self.role_mode == "shared_subject" and S:
            shared_subject_id = len(names)
            names.append("role_subject")

        for r in S:
            if self.role_mode == "relation_specific":
                role0[r] = len(names)
                names.append(f"role_arg0_{r}")
            else:
                role0[r] = shared_subject_id
            role1[r] = len(names)
            names.append(f"role_arg1_{r}")

        h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
        is_reified = torch.zeros(len(r), dtype=torch.bool)
        if S:
            is_reified = torch.isin(r, torch.tensor(sorted(S_set)))

        # kept edges, relabelled
        keep_idx = (~is_reified).nonzero().flatten()
        remap = torch.full((kg.num_relations,), -1, dtype=torch.long)
        for src, dst in new_id.items():
            remap[src] = dst
        kept_triples = torch.stack(
            [h[keep_idx], remap[r[keep_idx]], t[keep_idx]], dim=1
        )

        # reified edges: one fresh fact node per rewritten fact
        rei_idx = is_reified.nonzero().flatten()
        n_fresh = int(rei_idx.numel())
        f_ids = torch.arange(kg.num_nodes, kg.num_nodes + n_fresh, dtype=torch.long)
        r0 = torch.tensor([role0[int(x)] for x in r[rei_idx]], dtype=torch.long)
        r1 = torch.tensor([role1[int(x)] for x in r[rei_idx]], dtype=torch.long)
        rei_triples = torch.cat(
            [
                torch.stack([f_ids, r0, h[rei_idx]], dim=1),
                torch.stack([f_ids, r1, t[rei_idx]], dim=1),
            ],
            dim=0,
        )

        dst_kg = KG(
            triples=torch.cat([kept_triples, rei_triples], dim=0),
            num_nodes=kg.num_nodes + n_fresh,
            num_relations=len(names),
            num_semantic_nodes=kg.num_semantic_nodes,
            relation_names=names,
            name=f"{kg.name}+{self.name}",
        )
        rel_map = RelationMap(
            direct=dict(new_id),
            expanded={r_: [role0[r_], role1[r_]] for r_ in S},
        )
        mani = self._manifest(
            kg, dst_kg, rel_map,
            scope=self.scope, role_mode=self.role_mode, fraction=self.fraction,
            reified_relations=sorted(S_set), kept_relations=kept,
            num_reified_facts=n_fresh,
        )
        return SchemaView(dst_kg, mani)

    # -- query translation -------------------------------------------------

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        if rel_map.is_direct(relation):
            return [(rel_map.direct[relation], invert)]
        a0, a1 = rel_map.expanded[relation]
        if not invert:
            # x -r-> y  ==  exists f. arg0(f, x) and arg1(f, y)
            return [(a0, True), (a1, False)]
        return [(a1, True), (a0, False)]
