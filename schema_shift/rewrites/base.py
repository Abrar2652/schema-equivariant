"""Common interface for schema rewrites.

Every rewrite is a map ``T : KG -> KG`` accompanied by

* a **relation map** telling the query translator what happened to each relation,
* a **query translator** turning a source atom ``r(h, ?)`` into the target
  query that has provably the same answer set,
* a **manifest** recording seeds and fresh-node counts.

Rewrites never touch node ids ``[0, num_semantic_nodes)`` and never emit a fresh
node below that boundary; the answer-preservation validator checks both.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

import torch

from schema_shift.core.kg import KG, Manifest, RelationMap, SchemaView


@dataclass
class Atom:
    """One source-level semantic query ``r(h, ?)`` or ``r(?, t)``.

    ``direction`` is ``"tail"`` when the answer variable is the tail of the
    source relation, ``"head"`` when it is the head.
    """

    anchor: int
    relation: int
    direction: str  # "tail" | "head"


@dataclass
class TranslatedQuery:
    """Target-graph query with the same answer set as the source atom.

    ``hops`` is a list of ``(relation_id, invert)`` steps applied from ``anchor``.
    ``invert=True`` means traverse the relation against its stored direction.
    A single hop is an ordinary link-prediction query; two or more hops form an
    existential path (a ``2p``-style query) whose intermediate variables are
    *typed by construction* -- see ``validate.symbolic``.
    """

    anchor: int
    hops: list[tuple[int, bool]]

    @property
    def is_atomic(self) -> bool:
        return len(self.hops) == 1


class SchemaRewrite(abc.ABC):
    """Base class. Subclasses must be deterministic given ``seed``."""

    name: str = "rewrite"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    @abc.abstractmethod
    def transform(self, kg: KG) -> SchemaView:
        """Return the rewritten graph plus its manifest."""

    @abc.abstractmethod
    def translate_hop(self, relation: int, invert: bool,
                      rel_map: RelationMap) -> list[tuple[int, bool]]:
        """Expand one source traversal step into answer-equivalent target steps.

        Working at hop granularity (rather than whole queries) is what makes
        rewrites *composable*: the output of one rewrite's expansion is a list of
        steps in its target space, which the next rewrite can expand again.
        """

    def translate_query(self, atom: Atom, rel_map: RelationMap) -> TranslatedQuery:
        return TranslatedQuery(
            anchor=atom.anchor,
            hops=self.translate_hop(atom.relation, atom.direction == "head", rel_map),
        )

    # -- helpers shared by subclasses --------------------------------------

    def _generator(self) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.seed)
        return g

    def direct_relation_map(self, rel_map: RelationMap) -> dict[int, tuple[int, bool]]:
        """``source relation -> (view relation, orientation flipped)``.

        Needed because a rewrite may swap head and tail (T1 does, globally).
        When it does, the view's *tail* slot answers the source's *head*
        question, and any cross-view metric that pairs by slot instead of by
        semantic question compares two different queries. Experiment 1 measured
        EVC 0.007 for inversion before this existed -- an artefact, not a finding.
        """
        out: dict[int, tuple[int, bool]] = {}
        for r in rel_map.direct:
            q = self.translate_query(Atom(anchor=0, relation=r, direction="tail"), rel_map)
            assert q.is_atomic
            out[r] = q.hops[0]
        return out

    def map_direct_triples(self, triples: torch.Tensor, rel_map: RelationMap) -> torch.Tensor:
        """Map source facts into view space for the *filtered* evaluation set.

        Derived from ``translate_query`` so the filter set and the query can
        never drift apart -- the failure mode this exists to prevent is a rewrite
        that flips head/tail (T1) while the filter mask is still keyed on the
        source orientation, which silently makes every positive rank >= 2.

        Only facts whose relation survives as a plain edge type are mapped;
        rewritten relations are dropped because we never query them in the
        context-only design.
        """
        drm = self.direct_relation_map(rel_map)
        if not drm:
            return torch.zeros((0, 3), dtype=torch.long)
        # Vectorised: this runs over the whole filtered set (hundreds of thousands
        # of triples) once per view per fold, so a Python loop here dominated the
        # runtime of every experiment.
        n_rel = max(max(drm) + 1, int(triples[:, 1].max()) + 1) if len(triples) else 1
        new_rel = torch.full((n_rel,), -1, dtype=torch.long)
        flip = torch.zeros(n_rel, dtype=torch.bool)
        for src, (dst, inv) in drm.items():
            new_rel[src] = dst
            flip[src] = inv
        keep = new_rel[triples[:, 1]] >= 0
        tri = triples[keep]
        if not len(tri):
            return torch.zeros((0, 3), dtype=torch.long)
        f = flip[tri[:, 1]]
        h = torch.where(f, tri[:, 2], tri[:, 0])
        t = torch.where(f, tri[:, 0], tri[:, 2])
        return torch.stack([h, new_rel[tri[:, 1]], t], dim=1)

    def _manifest(self, src: KG, dst: KG, rel_map: RelationMap, **extra) -> Manifest:
        return Manifest(
            source_graph=src.name,
            rewrite_sequence=[self.name],
            seed=self.seed,
            source_fingerprint=src.fingerprint(),
            target_fingerprint=dst.fingerprint(),
            relation_map=rel_map,
            num_fresh_nodes=dst.num_fresh_nodes - src.num_fresh_nodes,
            extra=extra,
        )


def atoms_from_triples(triples: torch.Tensor) -> list[tuple[Atom, int]]:
    """Turn evaluation triples into (query atom, gold answer) pairs, both directions."""
    out: list[tuple[Atom, int]] = []
    for h, r, t in triples.tolist():
        out.append((Atom(anchor=h, relation=r, direction="tail"), t))
        out.append((Atom(anchor=t, relation=r, direction="head"), h))
    return out
