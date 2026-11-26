"""Core knowledge-graph container used by every schema rewrite.

Conventions that the whole codebase depends on:

* ``triples`` holds **base** facts only -- no inverse edges. Inverse edges are a
  backbone-specific augmentation and are added by the adapter, never stored here.
* Node ids ``[0, num_semantic_nodes)`` are the *semantic entity universe*. Every
  rewrite must keep these ids stable and append fresh representation nodes above
  them. This is what makes the primary (semantic-candidate) ranking universe
  comparable across views without any remapping.
* Relation ids are NOT stable across rewrites; a rewrite returns a
  ``RelationMap`` so queries can be translated exactly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch


@dataclass
class KG:
    """A typed directed multi-relational graph plus its semantic-entity universe."""

    triples: torch.Tensor  # (M, 3) long, columns = (head, relation, tail)
    num_nodes: int
    num_relations: int
    num_semantic_nodes: int
    relation_names: list[str]
    name: str = "kg"

    def __post_init__(self) -> None:
        assert self.triples.ndim == 2 and self.triples.shape[1] == 3, self.triples.shape
        assert self.triples.dtype == torch.long
        assert len(self.relation_names) == self.num_relations, (
            f"{len(self.relation_names)} names for {self.num_relations} relations"
        )
        assert self.num_semantic_nodes <= self.num_nodes
        if len(self.triples):
            assert int(self.triples[:, 0].max()) < self.num_nodes
            assert int(self.triples[:, 2].max()) < self.num_nodes
            assert int(self.triples[:, 1].max()) < self.num_relations

    # -- derived views -----------------------------------------------------

    @property
    def num_triples(self) -> int:
        return int(self.triples.shape[0])

    @property
    def num_fresh_nodes(self) -> int:
        """Representation nodes introduced by rewrites (never valid answers)."""
        return self.num_nodes - self.num_semantic_nodes

    def semantic_node_mask(self) -> torch.Tensor:
        m = torch.zeros(self.num_nodes, dtype=torch.bool)
        m[: self.num_semantic_nodes] = True
        return m

    def triple_set(self) -> set[tuple[int, int, int]]:
        return {(int(h), int(r), int(t)) for h, r, t in self.triples.tolist()}

    def fingerprint(self) -> str:
        """Order-independent content hash, for provenance manifests."""
        rows = sorted(map(tuple, self.triples.tolist()))
        payload = repr((rows, self.num_nodes, self.num_relations,
                        self.num_semantic_nodes, tuple(self.relation_names)))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def stats(self) -> dict:
        return {
            "name": self.name,
            "num_nodes": self.num_nodes,
            "num_semantic_nodes": self.num_semantic_nodes,
            "num_fresh_nodes": self.num_fresh_nodes,
            "num_relations": self.num_relations,
            "num_triples": self.num_triples,
            "fingerprint": self.fingerprint(),
        }


@dataclass
class RelationMap:
    """How a rewrite renamed / replaced relations.

    ``direct`` maps a source relation id to a target relation id when the
    relation survives as a plain edge type. ``expanded`` maps a source relation
    id to the ordered list of target relation ids that jointly encode it, which
    is what the query translator consumes.
    """

    direct: dict[int, int] = field(default_factory=dict)
    expanded: dict[int, list[int]] = field(default_factory=dict)

    def is_direct(self, r: int) -> bool:
        return r in self.direct


@dataclass
class Manifest:
    """Provenance for one generated view. Written next to every dataset."""

    source_graph: str
    rewrite_sequence: list[str]
    seed: int
    source_fingerprint: str
    target_fingerprint: str
    relation_map: RelationMap
    num_fresh_nodes: int
    extra: dict = field(default_factory=dict)
    validator_status: str = "unvalidated"

    def to_dict(self) -> dict:
        return {
            "source_graph": self.source_graph,
            "rewrite_sequence": list(self.rewrite_sequence),
            "seed": self.seed,
            "source_fingerprint": self.source_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "relation_map": {
                "direct": {str(k): v for k, v in self.relation_map.direct.items()},
                "expanded": {str(k): v for k, v in self.relation_map.expanded.items()},
            },
            "num_fresh_nodes": self.num_fresh_nodes,
            "validator_status": self.validator_status,
            "extra": self.extra,
        }


@dataclass
class SchemaView:
    """A rewritten graph together with everything needed to evaluate it fairly."""

    kg: KG
    manifest: Manifest

    def stats(self) -> dict:
        s = self.kg.stats()
        s["rewrite_sequence"] = self.manifest.rewrite_sequence
        s["validator_status"] = self.manifest.validator_status
        return s
