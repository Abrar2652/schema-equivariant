"""An encoding whose mediators and qualifiers are not produced by our rewrite procedure.

Source: WD50K statements (Galkin et al., 2020; github.com/migalkin/StarE at commit
b294b9e2, data/clean/wd50k/statements, CC BY 4.0). Every record is one Wikidata
statement:  subject, property, object [, qualifier property, qualifier value]*.
Which statements exist, which carry qualifiers, and which qualifier values are shared
between statements are facts of Wikidata, not choices of this benchmark.

Views (context-only protocol; query relations are kept as direct edges in every view,
and their statements' qualifiers are not used in any view):

  direct      derived binary projection: (s, P, o) for every training statement; qualifiers
              dropped; repeated (s, P, o) statements kept as parallel edges (multiset).
  native      Wikidata's statement-node layout for the background properties:
              s -p:P-> st,  st -ps:P-> o,  st -pq:Q-> v for each qualifier of that statement.
              One node per statement record. WD50K does not ship statement GUIDs, so node
              identities are assigned by us; structure, qualifiers and sharing are native.
  native_noq  the same statement nodes without qualifier edges (isolates the mediator
              from the additional qualifier information).
  deleted     background properties removed (reference).

Declared query family: (s, P, ?) and (?, P, o) over held-out main triples with P a query
relation of the fold; candidates are the WD50K entities; filters are all main triples.
For this family the answer sets are identical in direct and native (checked below);
qualifier-dependent questions are outside the family -- the projection loses them.

Normalizer: the frozen two-motif library at the default settings (s=2, tau=0.9, one
pass), plus s=1 and variant B for comparison. No tuning on this graph.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from baselines.canonicalization_variants import canonicalize_variant  # noqa: E402
from experiments.exp25_exact_recovery_audit import graph_hash  # noqa: E402
from experiments.exp01_brittleness import build_model  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from experiments.exp26_paired_evaluation import do_score  # noqa: E402
import rev_eval  # noqa: E402
from schema_shift.core.kg import KG  # noqa: E402

DATA = ROOT / "data" / "wd50k_native"


def load_statements():
    ents, props, out = {}, {}, {}
    for split in ("train", "valid", "test"):
        rows = []
        for line in (DATA / f"{split}.txt").read_text().splitlines():
            p = line.strip().split(",")
            if len(p) < 3:
                continue
            for e in [p[0], p[2]] + p[4::2]:
                ents.setdefault(e, len(ents))
            for r in [p[1]] + p[3::2]:
                props.setdefault(r, len(props))
            rows.append((ents[p[0]], props[p[1]], ents[p[2]],
                         tuple((props[p[i]], ents[p[i + 1]]) for i in range(3, len(p), 2))))
        out[split] = rows
    return out, ents, props


def build_views(train, n_ent, n_prop, pool: set[int], with_qualifiers: bool, mode: str):
    """Return KG and map main-property -> relation id for direct (query) relations."""
    rel_id: dict[tuple[str, int], int] = {}

    def rid(kind, p):
        return rel_id.setdefault((kind, p), len(rel_id))
    rows, n_nodes = [], n_ent
    stats = Counter()
    for s, p, o, quals in train:
        if p not in pool:
            rows.append((s, rid("wdt", p), o))
            continue
        if mode == "direct":
            rows.append((s, rid("wdt", p), o))
        elif mode == "deleted":
            continue
        else:
            st = n_nodes; n_nodes += 1
            rows.append((s, rid("p", p), st)); rows.append((st, rid("ps", p), o))
            stats["statement_nodes"] += 1
            if quals:
                stats["statement_nodes_with_qualifiers"] += 1
            if with_qualifiers:
                for q, v in quals:
                    rows.append((st, rid("pq", q), v)); stats["qualifier_edges"] += 1
    names = [f"{k}:{p}" for (k, p), _ in sorted(rel_id.items(), key=lambda kv: kv[1])]
    kg = KG(triples=torch.tensor(rows, dtype=torch.long), num_nodes=n_nodes, num_relations=len(names),
            num_semantic_nodes=n_ent, relation_names=names, name=f"WD50K+{mode}")
    direct = {p: i for (k, p), i in rel_id.items() if k == "wdt"}
    return kg, direct, dict(stats), rel_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", default="A:2:0.9,A:1:0.9,B:2:0.9,C:2:0.9,C:1:0.9")
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--dry", action="store_true", help="CPU only: build views, run normalizer, no scoring")
    ap.add_argument("--out", default=str(ROOT / "results" / "wikidata_statements"))
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    data, ents, props = load_statements()
    n_ent, n_prop = len(ents), len(props)
    train = data["train"]
    main_all = torch.tensor(sorted({(s, p, o) for sp in data.values() for s, p, o, _ in sp}), dtype=torch.long)
    train_main = {(s, p, o) for s, p, o, _ in train}
    test_main = torch.tensor(sorted({(s, p, o) for s, p, o, _ in data["test"]} - train_main), dtype=torch.long)
    folds = stratified_folds(test_main, n_prop, 5, args.seed)
    print(f"[WD50K] entities {n_ent} properties {n_prop} train statements {len(train)} "
          f"with qualifiers {sum(1 for x in train if x[3])} test main triples {len(test_main)}", flush=True)
    model = None
    if not args.dry:
        device = torch.device(f"cuda:{args.gpu}")
        if args.mem_gb > 0:
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2**30 / total), device)
        model = build_model(args.ckpt, device)
    rows, preds = [], {}
    stem = f"WD50K_ultra_n{args.cap}_seed{args.seed}_{args.tag}"
    for fi in [int(x) for x in args.folds.split(",")]:
        Q = set(folds[fi])
        pool = set(range(n_prop)) - Q
        sel = test_main[torch.isin(test_main[:, 1], torch.tensor(sorted(Q)))]
        if args.cap and len(sel) > args.cap:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.cap]]
        preds[fi] = {"queries_src": sel.clone(), "views": {}}
        bs = args.batch_size
        ref_direct = None
        for mode, wq in [("direct", False), ("native", True), ("native_noq", False), ("deleted", False)]:
            kg, direct, stats, rel_id = build_views(train, n_ent, n_prop, pool,
                                                    wq, "native" if mode.startswith("native") else mode)
            # the declared query family is answer-preserving: every query relation keeps the
            # identical directed edge set in this view as in the direct view
            qsets = {p: sorted((h, t) for h, r, t in kg.triples.tolist() if r == direct[p]) for p in Q if p in direct}
            if mode == "direct":
                ref_direct = (kg, qsets)
            else:
                assert qsets == {p: v for p, v in ref_direct[1].items()}, "query-relation edges differ across views"

            def to_view(tri, direct=direct):
                keep = torch.tensor([int(r) in direct for r in tri[:, 1]])
                t = tri[keep].clone()
                t[:, 1] = torch.tensor([direct[int(r)] for r in t[:, 1]])
                return t
            ev, vft = to_view(sel), to_view(main_all)
            assert len(ev) == len(sel)
            fl = torch.zeros(len(ev), dtype=torch.bool)
            base = {"dataset": "WD50K", "backbone": "ultra", "fold": fi, "seed": args.seed, "view": mode,
                    "n_triples": int(len(sel)), "view_nodes": kg.num_nodes, "view_triples": kg.num_triples,
                    "view_relations": kg.num_relations, "graph_hash": graph_hash(kg), **stats}
            if model is not None:
                t0 = time.time()
                res, bs = do_score(model, kg, ev, vft, fl, device, bs)
                preds[fi]["views"][mode] = res
                base.update({"mrr_scored": float((1.0 / res["ranks"].float()).mean()),
                             "seconds": round(time.time() - t0, 1)})
            rows.append(base)
            print(f"  [f{fi}] {mode:<28} " + json.dumps({k: v for k, v in base.items()
                                                         if k in ("mrr_scored", "view_nodes", "statement_nodes",
                                                                  "statement_nodes_with_qualifiers", "seconds")}), flush=True)
            if mode == "deleted":
                continue    # "direct" is normalized too: untouched-graph safety on a never-inspected graph
            # which statement nodes exist and whether they carry qualifiers (validation only)
            qualified = set()
            st = n_ent
            for s, p, o, quals in (train if mode.startswith("native") else []):
                if p in pool:
                    if quals:
                        qualified.add(st)
                    st += 1
            dkg = ref_direct[0]
            for cfg in args.configs.split(","):
                v, s_, tau = cfg.split(":"); s_, tau = int(s_), float(tau)
                ckg, rep = canonicalize_variant(kg, s_, tau, variant=v)
                dropped = rep["dropped_nodes"]
                genuine = sum(1 for n in dropped if n < n_ent)
                coll_plain = sum(1 for n in dropped if n >= n_ent and n not in qualified)
                coll_qual = sum(1 for n in dropped if n in qualified)
                n_st = st - n_ent
                # per-property recognition: fraction of background properties whose key was accepted
                acc_keys = {k["key"] for k in rep["key_rows"] if k["accepted"]}
                rej = Counter(k["reason"].split(":")[0] for k in rep["key_rows"] if not k["accepted"])
                remap = rep["kept_relation_map"]
                keep = torch.tensor([int(r) in remap for r in ev[:, 1]])
                cev = ev[keep].clone(); cev[:, 1] = torch.tensor([remap[int(r)] for r in cev[:, 1]])
                fk = torch.tensor([int(r) in remap for r in vft[:, 1]])
                cft = vft[fk].clone(); cft[:, 1] = torch.tensor([remap[int(r)] for r in cft[:, 1]])
                # edge-level comparison with the direct projection, restricted to background edges
                d_edges = Counter((h, t) for h, r, t in dkg.triples.tolist())
                c_edges = Counter((h, t) for h, r, t in ckg.triples.tolist() if h < n_ent and t < n_ent)
                row = {**{k: base[k] for k in ("dataset", "backbone", "fold", "seed", "n_triples")},
                       "view": f"{mode}+norm[{v}:s{s_}:tau{tau:g}:single]", "variant": v, "support": s_, "purity": tau,
                       "statement_nodes": n_st, "statement_nodes_with_qualifiers": len(qualified),
                       "collapsed_plain_statements": coll_plain, "collapsed_qualified_statements": coll_qual,
                       "genuine_entities_collapsed": genuine,
                       "recognition_coverage": (coll_plain + coll_qual) / max(n_st, 1),
                       "coverage_of_unqualified": coll_plain / max(n_st - len(qualified), 1),
                       "residual_statement_nodes": ckg.num_nodes - n_ent,
                       "keys_accepted": len(acc_keys), "keys_rejected": dict(rej),
                       "direct_edges_missing_after_norm": sum((d_edges - c_edges).values()),
                       "entity_edges_not_in_direct": sum((c_edges - d_edges).values()),
                       "queries_dropped": int((~keep).sum()), "graph_hash": graph_hash(ckg)}
                if model is not None and len(cev):
                    t0 = time.time()
                    res, bs = do_score(model, ckg, cev, cft, fl[keep], device, bs)
                    preds[fi]["views"][row["view"]] = {**res, "keep": keep}
                    row.update({"mrr_scored": float((1.0 / res["ranks"].float()).mean()),
                                "seconds": round(time.time() - t0, 1)})
                rows.append(row)
                print(f"  [f{fi}] {row['view']:<28} " + json.dumps({k: (round(x, 4) if isinstance(x, float) else x)
                                                                    for k, x in row.items() if k in (
                    "mrr_scored", "recognition_coverage", "coverage_of_unqualified", "collapsed_qualified_statements",
                    "genuine_entities_collapsed", "residual_statement_nodes", "keys_rejected",
                    "direct_edges_missing_after_norm", "entity_edges_not_in_direct")}), flush=True)
        if model is not None:
            torch.save(preds, out_dir / f"{stem}.pt")
        (out_dir / f"{stem}{'_dry' if args.dry else ''}.json").write_text(
            json.dumps({"args": vars(args), "source": "WD50K statements, StarE commit b294b9e2", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
