"""Symbolic query execution -- deliberately independent of any neural model.

This is the scientific safety rail: a rewrite is only ever called
answer-preserving because *this* executor says the answer sets are equal, never
because the transform "looks" lossless.
"""

from __future__ import annotations

from collections import defaultdict

import torch

from schema_shift.core.kg import KG
from schema_shift.rewrites.base import Atom, TranslatedQuery


class Index:
    """Adjacency index: ``fwd[(r, node)]`` = tails, ``bwd[(r, node)]`` = heads."""

    def __init__(self, kg: KG) -> None:
        self.fwd: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.bwd: dict[tuple[int, int], set[int]] = defaultdict(set)
        for h, r, t in kg.triples.tolist():
            self.fwd[(r, h)].add(t)
            self.bwd[(r, t)].add(h)
        self.kg = kg

    def step(self, nodes: set[int], relation: int, invert: bool) -> set[int]:
        table = self.bwd if invert else self.fwd
        out: set[int] = set()
        for n in nodes:
            out |= table.get((relation, n), set())
        return out

    def run(self, query: TranslatedQuery) -> set[int]:
        cur = {query.anchor}
        for relation, invert in query.hops:
            cur = self.step(cur, relation, invert)
            if not cur:
                return set()
        return cur


def source_answers(index: Index, atom: Atom) -> set[int]:
    invert = atom.direction == "head"
    return index.step({atom.anchor}, atom.relation, invert)


def check_answer_preservation(
    src_index: Index,
    dst_index: Index,
    atoms: list[Atom],
    translate,
    require_typed_intermediate: bool = True,
) -> dict:
    """Exact answer-set equality over ``atoms``. Returns a report; never repairs.

    ``require_typed_intermediate`` additionally asserts that no *fresh*
    representation node can appear as a final answer -- catching the failure mode
    where a translated query's last hop lands on mediator nodes.
    """
    n_ok = n_bad = 0
    failures: list[dict] = []
    n_sem = dst_index.kg.num_semantic_nodes
    for atom in atoms:
        want = source_answers(src_index, atom)
        got = dst_index.run(translate(atom))
        leaked = {a for a in got if a >= n_sem} if require_typed_intermediate else set()
        if got == want and not leaked:
            n_ok += 1
        else:
            n_bad += 1
            if len(failures) < 25:
                failures.append({
                    "atom": (atom.anchor, atom.relation, atom.direction),
                    "expected": sorted(want)[:10],
                    "got": sorted(got)[:10],
                    "fresh_node_leak": sorted(leaked)[:10],
                })
    return {
        "num_atoms": len(atoms),
        "num_preserved": n_ok,
        "num_violated": n_bad,
        "status": "pass" if n_bad == 0 else "fail",
        "failures": failures,
    }


def all_atoms(kg: KG, limit: int | None = None, seed: int = 0) -> list[Atom]:
    """Every ``r(h,?)`` and ``r(?,t)`` atom witnessed by the graph, optionally subsampled."""
    seen: set[tuple[int, int, str]] = set()
    atoms: list[Atom] = []
    for h, r, t in kg.triples.tolist():
        for anchor, direction in ((h, "tail"), (t, "head")):
            key = (anchor, r, direction)
            if key not in seen:
                seen.add(key)
                atoms.append(Atom(anchor=anchor, relation=r, direction=direction))
    if limit is not None and len(atoms) > limit:
        g = torch.Generator(); g.manual_seed(seed)
        idx = torch.randperm(len(atoms), generator=g)[:limit].tolist()
        atoms = [atoms[i] for i in idx]
    return atoms
