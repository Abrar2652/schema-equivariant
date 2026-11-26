"""Dataset-level acceptance audit and edge-level exact-recovery audit of the normalizer, CPU only.

For every graph instance used to support a recovery claim, run the normalizer
(variant A = default rule, B = purity over all eligible candidates) at several
(support, purity) settings, pass by pass, and compare the result with the source
graph at the level of directed, labeled edges under one global relation alignment.

The validator (not the normalizer) uses provenance: the source graph, the rewrite's
map of untouched relations and the semantic/introduced node boundary.

Usage: python experiments/exp25_exact_recovery_audit.py --dataset CoDExSmall
Outputs: results/recovery_audit/<dataset>.jsonl (one row per instance x config x pass)
         results/recovery_audit/<dataset>_keys.csv (key-level rows of interest)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from baselines.canonicalization import structural_canonicalize  # noqa: E402
from baselines.canonicalization_variants import canonicalize_variant  # noqa: E402
from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.compose import repeated_reification  # noqa: E402
from schema_shift.rewrites.freebase_cvt import FreebaseCVTExpansion, load_relation_names  # noqa: E402
from schema_shift.rewrites.mixed import MixedSchema  # noqa: E402
from schema_shift.rewrites.path_expansion import PathExpansion  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402

CONFIGS = [("A", 2, 0.9), ("B", 2, 0.9), ("A", 1, 0.9), ("B", 1, 0.9), ("A", 2, 0.0)]
MAX_PASS = 6


def graph_hash(kg) -> str:
    """Hash of the directed labeled edge multiset + node count (relation ids as given)."""
    rows = sorted(map(tuple, kg.triples.tolist()))
    return hashlib.sha256(repr((rows, kg.num_nodes, kg.num_relations)).encode()).hexdigest()[:16]


def compare(src, fin, kept_prov: dict[int, int] | None):
    """Edge-level comparison of ``fin`` against ``src`` under one relation alignment.

    Alignment (validation only): relations left untouched by rewrite and normalizer are
    paired by provenance; every remaining final relation is paired one-to-one with the
    unused source relation sharing the most directed edges. The declared equivalence is
    "equal up to a bijective renaming of relations, directions preserved".
    """
    by_edge: dict[tuple[int, int], list[int]] = defaultdict(list)
    src_cnt: Counter = Counter()
    for h, r, t in src.triples.tolist():
        by_edge[(h, t)].append(r)
        src_cnt[(h, r, t)] += 1
    fwd: Counter = Counter(); inv: Counter = Counter(); fin_size: Counter = Counter()
    fin_rows = fin.triples.tolist()
    for h, q, t in fin_rows:
        fin_size[q] += 1
        for r in set(by_edge.get((h, t), ())):
            fwd[(q, r)] += 1
        for r in set(by_edge.get((t, h), ())):
            inv[(q, r)] += 1
    # 1) relations the rewrite and the normalizer left untouched: aligned by provenance
    q2r: dict[int, int] = {}
    if kept_prov is not None:
        for r, q in kept_prov.items():
            if q is not None and q >= 0 and q in fin_size:
                q2r[q] = r
    used = set(q2r.values())
    # 2) every other final relation: one-to-one greedy assignment by directed-edge overlap
    for (q, r), c in sorted(fwd.items(), key=lambda kv: (-kv[1], kv[0])):
        if q in q2r or r in used:
            continue
        q2r[q] = r; used.add(r)
    best_f: dict[int, int] = {}
    best_i: dict[int, int] = {}
    for (q, r), c in fwd.items():
        best_f[q] = max(best_f.get(q, 0), c)
    for (q, r), c in inv.items():
        best_i[q] = max(best_i.get(q, 0), c)
    src_rels = {r for (_, r, _) in src_cnt}
    unaligned_q = [q for q in fin_size if q not in q2r]
    inverted_q = [q for q in fin_size if best_i.get(q, 0) > best_f.get(q, 0)]
    targets = Counter(q2r.values())
    merges_or_splits = sum(1 for r, c in targets.items() if c > 1)
    uncovered_src = sorted(src_rels - set(q2r.values()))
    bijection = (not unaligned_q and merges_or_splits == 0 and not uncovered_src
                 and len(fin_size) == len(src_rels))
    fin_cnt: Counter = Counter()
    for h, q, t in fin_rows:
        fin_cnt[(h, q2r.get(q, -1 - q), t)] += 1
    missing = src_cnt - fin_cnt
    spurious = fin_cnt - src_cnt
    ns = src.num_semantic_nodes
    endpoint_corrupt = sum(c for (h, _, t), c in spurious.items() if h >= ns or t >= ns)
    prov_viol = 0
    if kept_prov is not None:   # untouched relations that the normalizer destroyed or merged
        prov_viol = sum(1 for r, q in kept_prov.items()
                        if r in src_rels and (q is None or q < 0 or q not in fin_size))
    dup_src = sum(c - 1 for c in src_cnt.values() if c > 1)
    dup_fin = sum(c - 1 for c in fin_cnt.values() if c > 1)
    n_missing, n_spur = sum(missing.values()), sum(spurious.values())
    exact = (n_missing == 0 and n_spur == 0 and fin.num_nodes == src.num_nodes
             and bijection and not inverted_q and prov_viol == 0)
    return {
        "missing_edges": n_missing, "spurious_edges": n_spur,
        "endpoint_corrupt_edges": endpoint_corrupt,
        "residual_mediators": fin.num_nodes - src.num_nodes,
        "relations_src": len(src_rels), "relations_final": len(fin_size),
        "relation_bijection": bijection, "relations_inverted": len(inverted_q),
        "relations_unaligned": len(unaligned_q), "relation_collisions": merges_or_splits,
        "relations_uncovered": len(uncovered_src), "kept_relation_map_violations": prov_viol,
        "duplicate_triples_src": dup_src, "duplicate_triples_final": dup_fin,
        "exact_recovery": exact,
        "example_missing": [list(k) for k in list(missing)[:3]],
        "example_spurious": [list(k) for k in list(spurious)[:3]],
    }


def key_summary(rep, ns):
    """Shared-role coupling statistics for one pass (validation-only labels used)."""
    rows = rep["key_rows"]
    sup_roles, unsup_roles = defaultdict(int), defaultdict(int)
    for k in rows:
        for x in k["key"][1:]:
            (sup_roles if k["supported"] else unsup_roles)[(k["family"], x)] += k["support"]
    coupled = set(sup_roles) & set(unsup_roles)
    return {
        "keys": len(rows), "keys_supported": sum(k["supported"] for k in rows),
        "keys_accepted": sum(k["accepted"] for k in rows),
        "keys_rejected_support": sum(k["reason"] == "support" for k in rows),
        "keys_rejected_purity": sum(k["reason"].startswith("purity") for k in rows),
        "roles_shared_supported_and_unsupported": len(coupled),
        "rare_key_candidates_on_shared_roles": sum(unsup_roles[c] for c in coupled),
    }


def run_instance(name, src, view, kept_direct, meta, out_f, key_w, introduced_from):
    """``kept_direct``: source relation -> view relation for relations left untouched."""
    for variant, s, tau in CONFIGS:
        t0 = time.time()
        cur, kept_maps, prev_coll, passes = view, [], None, []
        state_hashes = {graph_hash(view): 0}
        first_keys = None
        yield_stop_at = None
        for p in range(1, MAX_PASS + 1):
            nxt, rep = canonicalize_variant(cur, s, tau, variant=variant)
            if p == 1:
                first_keys = rep["key_rows"]
                if variant == "A" and len(view.triples) < 400000:   # A == baselines.canonicalization, fingerprint check
                    sub, _ = structural_canonicalize(view, min_support=s, purity=tau)
                    assert sub.fingerprint() == nxt.fingerprint(), "variant A diverges from baselines.canonicalization"
            fp_nodes = sum(1 for n in rep["dropped_nodes"] if n < introduced_from)
            if rep["collapsed_nodes"] == 0:
                passes.append({"pass": p, "collapsed": 0, "stop": "converged"})
                break
            if (yield_stop_at is None and prev_coll is not None
                    and rep["collapsed_nodes"] < 0.05 * prev_coll):
                yield_stop_at = p     # the 5% rule would discard this pass and stop
            kept_maps.append(rep["kept_relation_map"])
            cur, prev_coll = nxt, rep["collapsed_nodes"]
            prov = None
            if kept_direct is not None:
                prov = {}
                for r, q in kept_direct.items():
                    ok = True
                    for m in kept_maps:
                        if q not in m:
                            ok = False; break
                        q = m[q]
                    prov[r] = q if ok else -1
            cmp_ = compare(src, cur, prov)
            h = graph_hash(cur)
            repeated = state_hashes.get(h)
            state_hashes.setdefault(h, p)
            passes.append({"pass": p, "collapsed": rep["collapsed_nodes"],
                           "genuine_nodes_collapsed": fp_nodes,
                           "recovered_on_dropped": rep["recovered_edges_on_dropped_nodes"],
                           "keys": key_summary(rep, introduced_from), "graph_hash": h,
                           "repeats_state_of_pass": repeated, **cmp_})
            if p == MAX_PASS:
                passes[-1]["stop"] = "cap"
        applied = [x for x in passes if x.get("collapsed", 0) > 0]
        conv = passes[-1].get("stop") == "converged"
        zero = compare(src, view, kept_direct) if not applied else None

        def state(k):   # result of applying the first k passes
            if k == 0:
                return {"passes_applied": 0, **zero} if zero else {"passes_applied": 0}
            x = dict(applied[k - 1]); x["passes_applied"] = k
            x["genuine_nodes_collapsed_total"] = sum(a["genuine_nodes_collapsed"] for a in applied[:k])
            return x
        pol = {
            "single_pass": {**state(min(1, len(applied))), "stop_reason": "single"},
            "iterate_cap6": {**state(len(applied)), "stop_reason": "converged" if conv else "cap"},
        }
        if yield_stop_at is not None:
            k = yield_stop_at - 1
            pol["iterate_yield5"] = {**state(k), "stop_reason": "yield"}
        else:
            pol["iterate_yield5"] = {**state(len(applied)), "stop_reason": "converged" if conv else "cap"}
        row = {"instance": name, **meta, "variant": variant, "support": s, "purity": tau,
               "view_hash": graph_hash(view), "src_hash": graph_hash(src),
               "view_nodes": view.num_nodes, "view_triples": view.num_triples,
               "policies": pol, "per_pass": passes, "seconds": round(time.time() - t0, 1)}
        out_f.write(json.dumps(row) + "\n"); out_f.flush()
        # key-level rows of interest (first pass)
        if first_keys is not None:
            _, _, rowsB = (None, None, None)
            for k in first_keys:
                interesting = (k["reason"].startswith("purity") and k["supported"]) or \
                              (k["reason"] == "support")
                if not interesting:
                    continue
                key_w.writerow([name, meta.get("fold"), meta.get("seed"), variant, s, tau,
                                "_".join(map(str, k["key"])), k["support"], k["supported"],
                                k["accepted"], k["reason"],
                                ";".join(f"{x['rel']}:{x['included_edges']}/{x['total_edges']}"
                                         for x in k["roles"])])
        print(f"  [{name} f{meta.get('fold')} s{meta.get('seed')}] {variant} s={s} tau={tau}: "
              + " | ".join(f"{k}: exact={v.get('exact_recovery')} miss={v.get('missing_edges')} "
                           f"spur={v.get('spurious_edges')} resid={v.get('residual_mediators')} "
                           f"fp={v.get('genuine_nodes_collapsed_total', 0)} [{v['stop_reason']}]"
                           for k, v in pol.items())
              + f" ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--depth2-folds", default="1,2")
    ap.add_argument("--depth3-folds", default="")
    ap.add_argument("--views", default="untouched,T2,T2_roleshare,PATH,MIXED,depth")
    ap.add_argument("--configs", default="", help="override: comma list VARIANT:s:tau")
    ap.add_argument("--out", default=str(ROOT / "results" / "recovery_audit"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.configs:
        global CONFIGS  # noqa: PLW0603
        CONFIGS = [(c.split(":")[0], int(c.split(":")[1]), float(c.split(":")[2])) for c in args.configs.split(",")]
    kg, eval_triples, _ = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, 5, 0)
    views = set(args.views.split(","))
    print(f"[source] {kg.stats()}", flush=True)
    N = kg.num_nodes
    with open(out / f"{args.dataset}.jsonl", "a") as f, \
            open(out / f"{args.dataset}_keys.csv", "a", newline="") as kf:
        kw = csv.writer(kf)
        if kf.tell() == 0:
            kw.writerow(["instance", "fold", "seed", "variant", "support", "purity", "key",
                         "key_support", "supported", "accepted", "reason", "roles_included/total"])
        if "untouched" in views:
            run_instance("untouched", kg, kg, {r: r for r in range(kg.num_relations)},
                         {"graph": args.dataset, "fold": None, "seed": None}, f, kw, N)
        fb_names = None
        if args.dataset == "FB15k237":
            fb_names = load_relation_names(Path(args.root) / "fb15k237" / "FB15k-237" / "raw")
            expandable = set(FreebaseCVTExpansion(fb_names).expandable())
        for fi in [int(x) for x in args.folds.split(",") if x != ""]:
            Q = folds[fi]
            pool = [r for r in range(kg.num_relations) if r not in set(Q)]
            todo = []
            if "T2" in views:
                todo.append(("T2", None, Reification(seed=0, scope="context", reify_relations=pool)))
            if "T2_roleshare" in views:
                todo.append(("T2_roleshare", None, Reification(seed=0, scope="context",
                                                                role_mode="shared_subject",
                                                                reify_relations=pool)))
            if "PATH" in views:
                todo.append(("PATH", None, PathExpansion(seed=0, scope="context", expand_relations=pool)))
            if "MIXED" in views:
                for sd in (0, 1):
                    todo.append(("MIXED", sd, MixedSchema(seed=sd, rewrite_relations=pool)))
            if "depth" in views:
                if str(fi) in args.depth2_folds.split(","):
                    todo.append(("T2_depth2", None, repeated_reification(kg, pool, 2, seed=0)))
                if str(fi) in args.depth3_folds.split(","):
                    todo.append(("T2_depth3", None, repeated_reification(kg, pool, 3, seed=0)))
            if fb_names is not None and "FBCVT" in views:
                fpool = sorted(expandable - set(Q))
                todo.append(("FB_CVT_expansion", None,
                             FreebaseCVTExpansion(fb_names, seed=0, expand_relations=fpool)))
            for vname, sd, rw in todo:
                view = rw.transform(kg)
                if hasattr(rw, "bind_manifest"):
                    rw.bind_manifest(view)
                kept = dict(view.manifest.relation_map.direct)
                run_instance(vname, kg, view.kg, kept,
                             {"graph": args.dataset, "fold": fi, "seed": sd}, f, kw, N)
                del view


if __name__ == "__main__":
    main()
