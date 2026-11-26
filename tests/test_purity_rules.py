"""Fixtures for the purity rules: what the reference normalizer does on shared roles,
genuine mediator-shaped nodes, mixed path positions and composed rewrites.

Run:  python -m pytest tests/test_purity_rules.py -q -s
Each test asserts the behavior that was OBSERVED and documents it; tests named
*_documents_* record a limitation rather than a desirable property.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.canonicalization import structural_canonicalize  # noqa: E402
from baselines.canonicalization_variants import canonicalize_variant, fixed_point_variant  # noqa: E402
from schema_shift.core.kg import KG  # noqa: E402
from schema_shift.rewrites.path_expansion import PathExpansion  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402


def kg_of(rows, ns, nrel=None):
    t = torch.tensor(rows, dtype=torch.long)
    nn = int(max(t[:, 0].max(), t[:, 2].max())) + 1
    nr = nrel or int(t[:, 1].max()) + 1
    return KG(triples=t, num_nodes=max(nn, ns), num_relations=nr, num_semantic_nodes=ns,
              relation_names=[f"r{i}" for i in range(nr)])


A, B, C = 0, 1, 2


def shared_role_fixture(n_ab=2, n_ac=1):
    """n_ab disjoint mediators with key (a,b), n_ac with key (a,c); distinct endpoints."""
    rows, ns = [], 2 * (n_ab + n_ac)
    f = ns
    for i in range(n_ab):
        rows += [(f, A, 2 * i), (f, B, 2 * i + 1)]; f += 1
    for j in range(n_ac):
        k = n_ab + j
        rows += [(f, A, 2 * k), (f, C, 2 * k + 1)]; f += 1
    return kg_of(rows, ns)


def keyrow(rep, key):
    return next(r for r in rep["key_rows"] if r["key"] == key)


def test_variantA_equals_reference_on_fixture():
    kg = shared_role_fixture()
    for s in (1, 2):
        for tau in (0.0, 0.9):
            sub, _ = structural_canonicalize(kg, min_support=s, purity=tau)
            mine, _ = canonicalize_variant(kg, s, tau, variant="A")
            assert sub.fingerprint() == mine.fingerprint()


def test_counterexample_supported_key_rejected():
    """Two (a,b) mediators + one (a,c), s=2, tau=0.9 -> supported key (a,b) REJECTED."""
    kg = shared_role_fixture(2, 1)
    out, rep = canonicalize_variant(kg, 2, 0.9, variant="A")
    r = keyrow(rep, ("R", A, B))
    assert r["support"] == 2 and r["supported"] and not r["accepted"]
    pa = next(x for x in r["roles"] if x["rel"] == A)
    pb = next(x for x in r["roles"] if x["rel"] == B)
    assert (pa["included_edges"], pa["total_edges"]) == (2, 3)      # pi_a = 2/3
    assert pb["purity"] == 1.0
    assert r["reason"] == f"purity:{A}"
    assert rep["collapsed_nodes"] == 0 and out.fingerprint() != ""
    # the reference function agrees
    sub, srep = structural_canonicalize(kg, min_support=2, purity=0.9)
    assert srep["collapsed_nodes"] == 0


def test_support1_accepts_everything_on_counterexample():
    kg = shared_role_fixture(2, 1)
    _, rep = canonicalize_variant(kg, 1, 0.9, variant="A")
    assert rep["collapsed_nodes"] == 3


def test_variantB_removes_the_coupling():
    kg = shared_role_fixture(2, 1)
    _, rep = canonicalize_variant(kg, 2, 0.9, variant="B")
    assert keyrow(rep, ("R", A, B))["accepted"]
    assert not keyrow(rep, ("R", A, C))["accepted"]        # still below support
    assert rep["collapsed_nodes"] == 2                       # (a,c) mediator is left encoded


def test_relation_specific_roles_are_immune():
    """Each key owns both of its roles -> no coupling between supported and rare keys."""
    rows = [(8, 0, 0), (8, 1, 1), (9, 0, 2), (9, 1, 3), (10, 2, 4), (10, 3, 5)]
    _, rep = canonicalize_variant(kg_of(rows, 8), 2, 0.9, variant="A")
    assert keyrow(rep, ("R", 0, 1))["accepted"] and rep["collapsed_nodes"] == 2


def test_rare_key_mass_threshold():
    """With s=2, tau=0.9 a shared role survives iff rare keys hold <= 10% of its edges."""
    seen = {}
    for n_ab, n_rare in [(9, 1), (10, 1), (18, 2), (19, 2), (8, 1)]:
        rows, ns, f = [], 2 * (n_ab + n_rare), 2 * (n_ab + n_rare)
        for i in range(n_ab):
            rows += [(f, 0, 2 * i), (f, 1, 2 * i + 1)]; f += 1
        for j in range(n_rare):                        # each rare key has its own object role
            k = n_ab + j
            rows += [(f, 0, 2 * k), (f, 2 + j, 2 * k + 1)]; f += 1
        _, rep = canonicalize_variant(kg_of(rows, ns), 2, 0.9, variant="A")
        seen[(n_ab, n_rare)] = keyrow(rep, ("R", 0, 1))["accepted"]
    assert seen == {(9, 1): True, (10, 1): True, (18, 2): True, (19, 2): True, (8, 1): False}


def test_genuine_mediator_shaped_nodes_rejected_by_purity_not_by_support():
    """Two genuine nodes with signature (0 in, 2 out) under relations that are mostly
    used elsewhere: support passes, purity rejects under both variants."""
    rows = [(0, 0, 1), (0, 1, 2), (3, 0, 4), (3, 1, 5)]            # shaped nodes 0 and 3
    rows += [(i, 0, i + 1) for i in range(6, 30)] + [(i, 1, i + 2) for i in range(6, 30)]
    kg = kg_of(rows, 40)
    # nodes 6.. have in-edges or more than two out-edges except the first few; count what fires
    for v in ("A", "B"):
        _, rep0 = canonicalize_variant(kg, 2, 0.0, variant=v)
        _, rep9 = canonicalize_variant(kg, 2, 0.9, variant=v)
        assert rep0["collapsed_nodes"] >= 2 and rep9["collapsed_nodes"] == 0


def test_path_positions_are_pooled_documents_convention():
    """The same relation used as an INCOMING role of one path key and the OUTGOING role
    of another is counted in one (family, relation) bucket; purity is not position-indexed."""
    r, s, u = 0, 1, 2
    rows, ns, f = [], 20, 20
    for i in range(3):               # x -r-> f -s-> y   (r incoming role)
        rows += [(2 * i, r, f), (f, s, 2 * i + 1)]; f += 1
    for i in range(3):               # x -u-> f -r-> y   (r outgoing role)
        rows += [(6 + 2 * i, u, f), (f, r, 7 + 2 * i)]; f += 1
    _, rep = canonicalize_variant(kg_of(rows, ns), 2, 0.9, variant="A")
    a = next(x for x in keyrow(rep, ("P", r, s))["roles"] if x["rel"] == r)
    assert (a["included_edges"], a["total_edges"]) == (6, 6)        # pooled over both positions
    assert rep["collapsed_nodes"] == 6 and rep["recovered_edges_on_dropped_nodes"] == 0


def test_family_separation():
    """A reification role does not lend purity to a path key using the same relation."""
    rows, ns, f = [], 30, 30
    for i in range(5):               # reification with roles (0, 1)
        rows += [(f, 0, 2 * i), (f, 1, 2 * i + 1)]; f += 1
    # two genuine chain nodes x -2-> g -0-> y, g semantic (ids 20, 21)
    rows += [(10, 2, 20), (20, 0, 11), (12, 2, 21), (21, 0, 13)]
    rows += [(14, 2, 15), (16, 2, 17), (18, 2, 19)]                 # relation 2 mostly elsewhere
    _, rep = canonicalize_variant(kg_of(rows, ns), 2, 0.9, variant="A")
    pk = keyrow(rep, ("P", 2, 0))
    assert pk["supported"] and not pk["accepted"]
    # ...and the two extra edges of relation 0 lower the reification role's purity to 10/12
    rk = keyrow(rep, ("R", 0, 1))
    assert next(x for x in rk["roles"] if x["rel"] == 0)["included_edges"] == 5
    assert not rk["accepted"]        # 5/7 < 0.9: genuine uses of a role relation block recovery


def _base(n=12):
    rows = [(i, 0, (i + 1) % n) for i in range(n)] + [(i, 1, (i + 3) % n) for i in range(n)]
    return kg_of(rows, n)


def test_composed_reification_recovers_level_by_level():
    kg = _base()
    v1 = Reification(scope="context", reify_relations=[0]).transform(kg).kg
    roles = [i for i, nm in enumerate(v1.relation_names) if nm.startswith("role_")]
    v2 = Reification(scope="context", reify_relations=roles).transform(v1).kg
    one, rep1 = canonicalize_variant(v2, 2, 0.9, variant="A")
    assert rep1["recovered_edges_on_dropped_nodes"] == 0
    assert one.num_nodes == v1.num_nodes                    # exactly one level removed
    fin, reps, why = fixed_point_variant(v2, 2, 0.9, "A")
    assert why == "converged" and fin.num_nodes == kg.num_nodes
    assert [r["collapsed_nodes"] for r in reps] == [24, 12, 0]


def test_composed_path_expansion_documents_failure():
    """Composed path expansion: inner and outer mediators all have signature (1,1), every
    key is supported and pure, so all 36 are accepted in ONE pass and recovered edges land
    on removed nodes. Observed outcome of iterating: the original relation-0 edges do come
    back on the second pass, but 12 spurious edges between 24 retained introduced nodes
    remain, so the result is NOT the original graph. The termination/exactness proof does
    not cover this case; neither variant repairs it."""
    kg = _base()
    v1 = PathExpansion(scope="context", expand_relations=[0]).transform(kg).kg
    roles = [i for i, nm in enumerate(v1.relation_names) if nm.startswith("role_")]
    v2 = PathExpansion(scope="context", expand_relations=roles).transform(v1).kg
    for v in ("A", "B"):
        out, rep = canonicalize_variant(v2, 2, 0.9, variant=v)
        assert rep["collapsed_nodes"] == 36                 # 12 outer + 24 inner at once
        assert rep["recovered_edges_on_dropped_nodes"] == 36
        fin, reps, why = fixed_point_variant(v2, 2, 0.9, v)
        assert why == "converged"
        orig0 = {(h, t) for h, r, t in kg.triples.tolist() if r == 0}
        got = [{(h, t) for h, r, t in fin.triples.tolist() if r == q}
               for q in range(fin.num_relations)]
        assert orig0 in got                                  # edges restored ...
        assert fin.num_fresh_nodes == 24                     # ... but 24 introduced nodes remain
        assert fin.num_triples == kg.num_triples + 12        # joined by 12 spurious edges
        assert fin.num_relations == kg.num_relations + 1
    # single-level path expansion is recovered exactly
    one, rep = canonicalize_variant(v1, 2, 0.9, variant="A")
    assert rep["recovered_edges_on_dropped_nodes"] == 0 and one.num_nodes == kg.num_nodes
    assert {(h, t) for h, r, t in kg.triples.tolist() if r == 0} in \
        [{(h, t) for h, r, t in one.triples.tolist() if r == q} for q in range(one.num_relations)]


def test_position_pooling_collapses_genuine_node_between_mediators_documents_A_and_C():
    """Path-expanded view: a genuine entity g with exactly one incoming and one outgoing
    rewritten fact sits between two created mediators, x -s-> f1 -t-> g -s-> f2 -t-> y.
    Its key (t, s) is supported and, because variant A pools both path positions, 'pure':
    every t edge leaves a candidate and every s edge enters one. A collapses g together
    with f1 and f2. The original edges are restored, but an isolated spurious edge between
    the two leftover mediators remains. Position-indexed purity (C) rejects the key."""
    S, T = 0, 1
    rows, ns, f = [], 40, 40
    chains = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]            # x -> g -> y, g genuine with degree (1,1)
    orig = []
    for x, g, y in chains:
        orig += [(x, g), (g, y)]
    orig += [(10 + i, 20 + i) for i in range(8)]            # plain facts of the same relation
    for h, t in orig:
        rows += [(h, S, f), (f, T, t)]; f += 1
    kg = kg_of(rows, ns)
    outA, repA = canonicalize_variant(kg, 2, 0.9, variant="A")
    assert sum(1 for n in repA["dropped_nodes"] if n < ns) == 3           # the three genuine g
    assert repA["recovered_edges_on_dropped_nodes"] == 9   # 6 restored facts end at a collapsed g; 3 junk edges
    ent = {(h, t) for h, r, t in outA.triples.tolist() if h < ns and t < ns}
    assert ent == set(orig)                                               # facts restored ...
    assert outA.num_fresh_nodes == 6 and outA.num_triples == len(orig) + 3   # ... plus junk
    outC, repC = canonicalize_variant(kg, 2, 0.9, variant="C")
    assert all(n >= ns for n in repC["dropped_nodes"])
    assert outC.num_fresh_nodes == 0 and outC.num_triples == len(orig)
    assert {(h, t) for h, r, t in outC.triples.tolist()} == set(orig)


def test_variantC_equals_A_on_reification_family():
    kg = shared_role_fixture(9, 1)
    a, _ = canonicalize_variant(kg, 2, 0.9, variant="A")
    c, _ = canonicalize_variant(kg, 2, 0.9, variant="C")
    assert a.fingerprint() == c.fingerprint()
