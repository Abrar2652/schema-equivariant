"""Answer-preservation tests on tiny hand-built graphs where truth is obvious.

Plan rule: no model runs until every rewrite passes these.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from schema_shift.core.kg import KG
from schema_shift.rewrites.base import Atom
from schema_shift.rewrites.inverse import RelationInversion
from schema_shift.rewrites.path_expansion import PathExpansion
from schema_shift.rewrites.permutation import RelationPermutation
from schema_shift.rewrites.reification import Reification
from schema_shift.validate.symbolic import Index, all_atoms, check_answer_preservation


def toy() -> KG:
    #   0 -r0-> 1 -r1-> 2 ,  0 -r0-> 2 ,  3 -r2-> 1
    tri = torch.tensor([[0, 0, 1], [1, 1, 2], [0, 0, 2], [3, 2, 1]], dtype=torch.long)
    return KG(tri, num_nodes=4, num_relations=3, num_semantic_nodes=4,
              relation_names=["r0", "r1", "r2"], name="toy")


def _roundtrip(kg, rewrite, atoms=None):
    view = rewrite.transform(kg)
    if hasattr(rewrite, "bind_manifest"):
        rewrite.bind_manifest(view)
    atoms = atoms if atoms is not None else all_atoms(kg)
    rep = check_answer_preservation(
        Index(kg), Index(view.kg), atoms,
        lambda a: rewrite.translate_query(a, view.manifest.relation_map),
    )
    return view, rep


def test_permutation_is_answer_preserving():
    _, rep = _roundtrip(toy(), RelationPermutation(seed=0))
    assert rep["status"] == "pass", rep["failures"]


def test_inverse_is_answer_preserving():
    for frac in (0.34, 0.67, 1.0):
        _, rep = _roundtrip(toy(), RelationInversion(seed=1, fraction=frac))
        assert rep["status"] == "pass", (frac, rep["failures"])


def test_reification_is_answer_preserving():
    for mode in ("relation_specific", "shared_subject"):
        _, rep = _roundtrip(toy(), Reification(seed=2, scope="all", role_mode=mode))
        assert rep["status"] == "pass", (mode, rep["failures"])


def test_context_reification_preserves_kept_relation_atoms():
    """The primary diagnostic: kept-relation atoms must be *identical*, 1 hop."""
    kg = toy()
    rw = Reification(seed=0, scope="context", reify_relations=[1, 2])
    view = rw.transform(kg)
    kept_atoms = [a for a in all_atoms(kg) if a.relation not in {1, 2}]
    rep = check_answer_preservation(
        Index(kg), Index(view.kg), kept_atoms,
        lambda a: rw.translate_query(a, view.manifest.relation_map))
    assert rep["status"] == "pass", rep["failures"]
    for a in kept_atoms:
        assert rw.translate_query(a, view.manifest.relation_map).is_atomic


def test_path_expansion_is_answer_preserving():
    _, rep = _roundtrip(toy(), PathExpansion(seed=3, scope="all"))
    assert rep["status"] == "pass", rep["failures"]


def test_fresh_nodes_are_above_semantic_boundary():
    kg = toy()
    view = Reification(seed=0, scope="all").transform(kg)
    assert view.kg.num_semantic_nodes == kg.num_nodes
    assert view.kg.num_fresh_nodes == kg.num_triples
    fresh = torch.arange(view.kg.num_semantic_nodes, view.kg.num_nodes)
    assert not view.kg.semantic_node_mask()[fresh].any()


def test_deterministic_transform_with_seed():
    kg = toy()
    a = Reification(seed=7, scope="all").transform(kg).kg.fingerprint()
    b = Reification(seed=7, scope="all").transform(kg).kg.fingerprint()
    assert a == b
    # For T0 the graph content is what must differ across seeds, so build a KG
    # whose relations are distinguishable (distinct heads), not one where any
    # relation permutation happens to be an automorphism.
    n = 20
    wide = KG(torch.stack([torch.arange(n), torch.arange(n),
                           torch.arange(n) + n], dim=1),
              num_nodes=2 * n, num_relations=n, num_semantic_nodes=2 * n,
              relation_names=[f"r{i}" for i in range(n)], name="wide")
    seeds = {RelationPermutation(seed=s).transform(wide).kg.fingerprint() for s in range(5)}
    assert len(seeds) == 5, seeds
    maps = [tuple(sorted(RelationPermutation(seed=s).transform(wide)
                         .manifest.relation_map.direct.items())) for s in range(5)]
    assert len(set(maps)) == 5


def test_negative_corruption_changes_answers():
    """A meaning-changing rewrite must actually change the answer set."""
    kg = toy()
    rw = Reification(seed=0, scope="all")
    view = rw.transform(kg)
    corrupt = view.kg.triples.clone()
    # reconnect one arg1 role edge to a different entity
    role1 = [i for i, n in enumerate(view.kg.relation_names) if n.startswith("role_arg1")]
    idx = (corrupt[:, 1] == role1[0]).nonzero().flatten()[0]
    corrupt[idx, 2] = (corrupt[idx, 2] + 1) % kg.num_semantic_nodes
    bad = KG(corrupt, view.kg.num_nodes, view.kg.num_relations,
             view.kg.num_semantic_nodes, view.kg.relation_names, "corrupt")
    rep = check_answer_preservation(
        Index(kg), Index(bad), all_atoms(kg),
        lambda a: rw.translate_query(a, view.manifest.relation_map))
    assert rep["status"] == "fail", "corruption must be detected as meaning-changing"


def test_nested_subsets():
    from schema_shift.rewrites.reification import nested_relation_subset
    s25 = set(nested_relation_subset(40, 0.25, seed=0))
    s50 = set(nested_relation_subset(40, 0.50, seed=0))
    s75 = set(nested_relation_subset(40, 0.75, seed=0))
    assert s25 < s50 < s75




def test_composition_is_answer_preserving():
    from schema_shift.compose import Composition, repeated_reification
    kg = toy()
    for depth in (1, 2, 3):
        comp = repeated_reification(kg, [1, 2], depth=depth, seed=0)
        view = comp.transform(kg)
        kept = [a for a in all_atoms(kg) if a.relation not in {1, 2}]
        rep = check_answer_preservation(
            Index(kg), Index(view.kg), kept,
            lambda a: comp.translate_query(a, view.manifest.relation_map))
        assert rep["status"] == "pass", (depth, rep["failures"])
        # query relations stay direct, so the query stays atomic at every depth
        for a in kept:
            assert comp.translate_query(a, view.manifest.relation_map).is_atomic


def test_composition_full_scope_expands_path_length():
    """Depth d must turn one source edge into 2**d target hops."""
    from schema_shift.compose import Composition
    from schema_shift.rewrites.reification import Reification
    kg = toy()
    for depth in (1, 2, 3):
        cur, stages, targets = kg, [], list(range(kg.num_relations))
        for d in range(depth):
            st = Reification(seed=d, scope="context", reify_relations=targets)
            v = st.transform(cur)
            stages.append(st)
            targets = sorted({x for p in v.manifest.relation_map.expanded.values() for x in p})
            cur = v.kg
        comp = Composition(stages)
        view = comp.transform(kg)
        q = comp.translate_query(Atom(0, 0, "tail"), view.manifest.relation_map)
        assert len(q.hops) == 2 ** depth, (depth, len(q.hops))
        rep = check_answer_preservation(
            Index(kg), Index(view.kg), all_atoms(kg),
            lambda a: comp.translate_query(a, view.manifest.relation_map))
        assert rep["status"] == "pass", (depth, rep["failures"])


def test_canonicalizer_roundtrip():
    """Structural canonicalization must invert a uniform reification exactly."""
    from baselines.canonicalization import partial_canonicalize, structural_canonicalize
    kg = toy()
    view = Reification(seed=0, scope="all").transform(kg)
    canon, rep = structural_canonicalize(view.kg, min_support=1)
    assert canon.num_fresh_nodes == 0, rep
    # relation ids are renamed, so compare the partition of edges by relation
    def signature(k):
        by_rel = {}
        for h, r, t in k.triples.tolist():
            by_rel.setdefault(r, set()).add((h, t))
        return sorted(tuple(sorted(v)) for v in by_rel.values())
    assert signature(canon) == signature(kg), (signature(canon), signature(kg))
    # partial recognition must leave the unrecognised motifs standing
    half, rep2 = partial_canonicalize(view.kg, 0.0, min_support=1)
    assert half.num_fresh_nodes == view.kg.num_fresh_nodes, rep2


def test_mixed_schema_is_answer_preserving_and_multi_motif():
    from schema_shift.rewrites.mixed import MixedSchema
    kg = KG(torch.tensor([[0, 0, 1], [1, 1, 2], [0, 2, 3], [3, 3, 1], [2, 4, 0],
                          [1, 5, 3], [3, 6, 2], [0, 7, 2]], dtype=torch.long),
            num_nodes=4, num_relations=8, num_semantic_nodes=4,
            relation_names=[f"r{i}" for i in range(8)], name="toy8")
    query_rels = [0, 1]
    rw = MixedSchema(seed=0, rewrite_relations=[r for r in range(8) if r not in query_rels])
    view = rw.transform(kg)
    atoms = [a for a in all_atoms(kg) if a.relation in query_rels]
    rep = check_answer_preservation(
        Index(kg), Index(view.kg), atoms,
        lambda a: rw.translate_query(a, view.manifest.relation_map))
    assert rep["status"] == "pass", rep["failures"]
    # more than one motif must actually be present
    ex = view.manifest.extra
    present = sum(bool(ex[k]) for k in ("reified_specific", "reified_shared", "path_expanded"))
    assert present >= 2, ex


def test_freebase_cvt_expansion_is_answer_preserving():
    from schema_shift.rewrites.freebase_cvt import FreebaseCVTExpansion, split_cvt
    assert split_cvt("/tv/tv_program/regular_cast./tv/regular_tv_appearance/actor") == \
        ("/tv/tv_program/regular_cast", "/tv/regular_tv_appearance/actor")
    assert split_cvt("/people/person/profession") is None
    names = ["/a/b/c", "/d/e/f./g/h/i", "/j/k/l./m/n/o", "/p/q/r"]
    kg = KG(torch.tensor([[0, 0, 1], [0, 1, 2], [1, 1, 3], [2, 2, 0], [3, 3, 1]],
                         dtype=torch.long),
            num_nodes=4, num_relations=4, num_semantic_nodes=4,
            relation_names=names, name="fbtoy")
    rw = FreebaseCVTExpansion(names, seed=0, expand_relations=[1, 2])
    assert rw.expandable() == [1, 2]
    view = rw.transform(kg)
    rep = check_answer_preservation(
        Index(kg), Index(view.kg), all_atoms(kg),
        lambda a: rw.translate_query(a, view.manifest.relation_map))
    assert rep["status"] == "pass", rep["failures"]
    # mediators are fresh nodes and never legal answers
    assert view.kg.num_fresh_nodes == 3


def test_shortcut_augment_is_non_destructive_and_answer_preserving():
    from baselines.canonicalization import shortcut_augment
    kg = toy()
    view = Reification(seed=0, scope="all").transform(kg)
    aug, rep = shortcut_augment(view.kg, min_support=1)
    # nothing removed: every original triple of the view survives verbatim
    assert set(map(tuple, view.kg.triples.tolist())) <= set(map(tuple, aug.triples.tolist()))
    assert aug.num_nodes == view.kg.num_nodes
    assert rep["shortcuts_added"] == kg.num_triples
    # the added shortcuts reproduce the source edge set under a relation renaming
    def sig(k, rels):
        by = {}
        for h, r, t in k.triples.tolist():
            if r in rels:
                by.setdefault(r, set()).add((h, t))
        return sorted(tuple(sorted(v)) for v in by.values())
    new_rels = set(range(view.kg.num_relations, aug.num_relations))
    assert sig(aug, new_rels) == sig(kg, set(range(kg.num_relations)))
    # and it is a no-op on a graph with no motif
    same, rep2 = shortcut_augment(kg, min_support=1)
    assert rep2["shortcuts_added"] == 0 and same.num_triples == kg.num_triples


def test_canonicalizer_recovers_path_motif():
    """The Freebase CVT shape (x -a-> f -b-> y) must be recovered, not just reification."""
    from baselines.canonicalization import structural_canonicalize
    kg = toy()
    view = PathExpansion(seed=0, scope="all").transform(kg)
    blind_reif_only, rep0 = structural_canonicalize(view.kg, min_support=1, motifs=("reification",))
    assert rep0["collapsed_nodes"] == 0, "reification-only normaliser must be blind to the path motif"
    canon, rep = structural_canonicalize(view.kg, min_support=1)
    assert canon.num_fresh_nodes == 0, rep
    def signature(k):
        by = {}
        for h, r, t in k.triples.tolist():
            by.setdefault(r, set()).add((h, t))
        return sorted(tuple(sorted(v)) for v in by.values())
    assert signature(canon) == signature(kg)
