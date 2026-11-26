"""Sequential composition of schema rewrites.

Composition is the paper's central OOD axis, so it has to be exact rather than
approximate: the composed translator is built by expanding each hop of one
rewrite's output through the next rewrite, and the answer-preservation validator
is run on the composed pair, not assumed from the parts.

In *context* scope the composition keeps every evaluation query atomic at every
depth, because the query relations are never rewritten. What grows with depth is
the number of graph hops separating two semantic entities: one original edge
becomes 2 hops at depth 1, 4 at depth 2, 2^d at depth d. That is exactly the
quantity an L-layer message-passing KGFM has a bounded budget for, which makes
depth the sharpest available test of the receptive-field explanation.
"""

from __future__ import annotations

from schema_shift.core.kg import KG, Manifest, RelationMap, SchemaView
from schema_shift.rewrites.base import SchemaRewrite


class Composition(SchemaRewrite):
    """Apply rewrites left to right; ``translate_hop`` expands through all of them."""

    def __init__(self, stages: list[SchemaRewrite], name: str | None = None) -> None:
        super().__init__(seed=stages[0].seed if stages else 0)
        self.stages = stages
        self.name = name or "+".join(s.name for s in stages)
        self._maps: list[RelationMap] = []

    @property
    def depth(self) -> int:
        return len(self.stages)

    def transform(self, kg: KG) -> SchemaView:
        cur, maps, names = kg, [], []
        for stage in self.stages:
            view = stage.transform(cur)
            if hasattr(stage, "bind_manifest"):
                stage.bind_manifest(view)
            maps.append(view.manifest.relation_map)
            names.extend(view.manifest.rewrite_sequence)
            cur = view.kg
        self._maps = maps

        # the composed relation map is only used to look up which SOURCE relations
        # survived as plain edges end to end; hop expansion uses the stage maps
        composed = RelationMap()
        for r in range(kg.num_relations):
            hops = self._expand(r, False, 0)
            if len(hops) == 1:
                composed.direct[r] = hops[0][0]
            else:
                composed.expanded[r] = [h[0] for h in hops]

        cur.name = f"{kg.name}+{self.name}"
        mani = Manifest(
            source_graph=kg.name, rewrite_sequence=names, seed=self.seed,
            source_fingerprint=kg.fingerprint(), target_fingerprint=cur.fingerprint(),
            relation_map=composed, num_fresh_nodes=cur.num_fresh_nodes - kg.num_fresh_nodes,
            extra={"depth": self.depth,
                   "stage_names": [s.name for s in self.stages]},
        )
        return SchemaView(cur, mani)

    def _expand(self, relation: int, invert: bool, i: int) -> list[tuple[int, bool]]:
        if i >= len(self.stages):
            return [(relation, invert)]
        out: list[tuple[int, bool]] = []
        for r, inv in self.stages[i].translate_hop(relation, invert, self._maps[i]):
            out.extend(self._expand(r, inv, i + 1))
        return out

    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        assert self._maps, "call transform() before translating"
        return self._expand(relation, invert, 0)


def repeated_reification(kg: KG, first_stage_relations: list[int], depth: int,
                         seed: int = 0, role_mode: str = "relation_specific") -> Composition:
    """Reify a relation subset, then reify the role relations it produced, d times.

    Stage 1 rewrites ``first_stage_relations``; every later stage rewrites exactly
    the role relations introduced by the previous stage, so the query relations
    stay direct at every depth and the evaluation query stays a single hop.
    """
    from schema_shift.rewrites.reification import Reification

    stages: list[SchemaRewrite] = []
    cur, targets = kg, list(first_stage_relations)
    for d in range(depth):
        stage = Reification(seed=seed + d, scope="context", role_mode=role_mode,
                            reify_relations=targets)
        view = stage.transform(cur)
        stages.append(stage)
        rm = view.manifest.relation_map
        targets = sorted({rid for pair in rm.expanded.values() for rid in pair})
        cur = view.kg
    return Composition(stages, name=f"T2depth{depth}_{role_mode}")
