"""Mixed local schema: different facts encoded differently inside one graph.

This is the setting that decides whether a learned method is needed at all.
On a *uniformly* rewritten synthetic graph a fresh fact
node is trivially recognisable -- no incoming edges, exactly two outgoing ones,
a consistent relation pair -- so a short structural canonicalizer inverts the
rewrite and the learned method has nothing to offer.

Real knowledge graphs are not uniform. Wikidata ships the same claim both as a
truthy triple and as a statement node; Freebase mixes direct relations with CVT
mediators; ontologies evolve, so one graph carries several generations of
modelling decisions at once. ``MixedSchema`` reproduces that: it partitions the
rewritten relations and encodes each part differently -- some left direct, some
reified with relation-specific roles, some with a shared subject role, some
path-expanded -- so no single global rule inverts the graph and a canonicalizer
must recognise several motifs, tell them apart, and leave the direct facts alone.

Answer preservation still holds exactly: each part is rewritten by a validated
primitive and query relations are never touched.
"""

from __future__ import annotations

import torch

from schema_shift.core.kg import KG, RelationMap, SchemaView
from schema_shift.rewrites.base import SchemaRewrite
from schema_shift.rewrites.path_expansion import PathExpansion
from schema_shift.rewrites.reification import Reification


class MixedSchema(SchemaRewrite):
    """Apply several encodings to disjoint slices of the rewritten relation set."""

    name = "T5_mixed_schema"

    def __init__(self, seed: int = 0, rewrite_relations: list[int] | None = None,
                 shares: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)) -> None:
        """``shares`` = (left direct, relation-specific reified, shared-subject reified, path-expanded)."""
        super().__init__(seed)
        self.rewrite_relations = sorted(rewrite_relations or [])
        assert abs(sum(shares) - 1.0) < 1e-6, shares
        self.shares = shares
        self.name = "T5_mixed_schema"
        self._stage_maps: list[tuple[str, RelationMap]] = []

    def _partition(self) -> list[list[int]]:
        g = torch.Generator(); g.manual_seed(self.seed)
        rs = self.rewrite_relations
        order = [rs[i] for i in torch.randperm(len(rs), generator=g).tolist()]
        cuts, acc = [], 0.0
        for frac in self.shares[:-1]:
            acc += frac
            cuts.append(int(round(acc * len(order))))
        parts, prev = [], 0
        for c in cuts + [len(order)]:
            parts.append(sorted(order[prev:c]))
            prev = c
        return parts

    def transform(self, kg: KG) -> SchemaView:
        direct, spec, shared, path = self._partition()
        stages: list[tuple[str, SchemaRewrite]] = []
        if spec:
            stages.append(("reif_specific", Reification(
                seed=self.seed, scope="context", role_mode="relation_specific",
                reify_relations=spec)))
        if shared:
            stages.append(("reif_shared", Reification(
                seed=self.seed + 1, scope="context", role_mode="shared_subject",
                reify_relations=shared)))
        if path:
            stages.append(("path_expand", PathExpansion(
                seed=self.seed + 2, scope="context", expand_relations=path)))

        cur = kg
        self._stage_maps = []
        # relations are renumbered by each stage, so carry a running source->current map
        running = {r: r for r in range(kg.num_relations)}
        for label, stage in stages:
            # re-target the stage at the CURRENT ids of its relations
            targets = sorted(running[r] for r in
                             (spec if label == "reif_specific" else
                              shared if label == "reif_shared" else path))
            if label == "path_expand":
                stage.expand_relations = targets
            else:
                stage.reify_relations = targets
            view = stage.transform(cur)
            rm = view.manifest.relation_map
            running = {src: rm.direct[cur_id] for src, cur_id in running.items()
                       if cur_id in rm.direct}
            self._stage_maps.append((label, rm))
            cur = view.kg

        cur.name = f"{kg.name}+{self.name}"
        composed = RelationMap(direct=dict(running))
        mani = self._manifest(kg, cur, composed,
                              left_direct=direct, reified_specific=spec,
                              reified_shared=shared, path_expanded=path,
                              shares=list(self.shares))
        return SchemaView(cur, mani)

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        # every evaluation relation is left direct by construction (it is never in
        # ``rewrite_relations``), so a hop is a single renamed step
        return [(rel_map.direct[relation], invert)]
