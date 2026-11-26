"""Unified paired evaluation: recovery across backbones, threshold/support/stopping
sensitivity, and per-query prediction artifacts for the diagnosis analyses.

Per fold of the relation partition (identical to the main protocol: same folds,
same query subsample rule randperm(seed+fold)[:cap], same candidates and filters):

  original | original_repeat | deleted | noise | T2 | ROLESHARE | MIXED | depth2
  and, for each of those marked with +norm, the normalized graph under every
  requested normalizer configuration  VARIANT:s:tau:policy.

Every scored condition stores per-query ranks and top-1 predictions; every normalized
graph is compared edge-by-edge with the source graph (validation only). Identical
graphs (exact hash of edges, relation ids, query triples and filters) are scored once
and the deterministic scores reused; reuse is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from baselines.canonicalization_variants import canonicalize_variant  # noqa: E402
from experiments.exp25_exact_recovery_audit import compare, graph_hash  # noqa: E402
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.adapters.ultra_adapter import FilterIndex, kg_to_ultra_data, score_view  # noqa: E402
from schema_shift.compose import repeated_reification  # noqa: E402
from schema_shift.rewrites.ablation import EvidenceDeletion, MatchedStructureNoise  # noqa: E402
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.mixed import MixedSchema  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402

DATA_BUILDER = kg_to_ultra_data
FLOORS = (EvidenceDeletion, MatchedStructureNoise)


def thash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:16]


def do_score(model, kg, ev, ftri, flipped, device, bs):
    """Score with automatic batch halving on OOM (scores do not depend on batch size)."""
    while True:
        try:
            data = DATA_BUILDER(kg, ev)
            out = score_view(model, data, ev, ev, FilterIndex(ftri), kg.num_semantic_nodes,
                             device, bs, flipped=flipped)
            return ({"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
                     "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])}, bs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"    [oom] retry with batch {bs}", flush=True)


def normalize(view_kg, src_kg, kept_direct, variant, s, tau, max_pass=6):
    """Run up to max_pass passes once; return the state after each applied pass."""
    cur, maps, states, prev, yield_at, conv = view_kg, [], [], None, None, False
    for p in range(1, max_pass + 1):
        nxt, rep = canonicalize_variant(cur, s, tau, variant=variant)
        if rep["collapsed_nodes"] == 0:
            conv = True
            break
        if yield_at is None and prev is not None and rep["collapsed_nodes"] < 0.05 * prev:
            yield_at = p
        maps.append(rep["kept_relation_map"])
        cur, prev = nxt, rep["collapsed_nodes"]
        fp = sum(1 for n in rep["dropped_nodes"] if n < src_kg.num_nodes)
        states.append({"kg": cur, "maps": list(maps), "collapsed": rep["collapsed_nodes"],
                       "genuine_nodes_collapsed": fp + (states[-1]["genuine_nodes_collapsed"] if states else 0)})
    return states, conv, yield_at


def policy_state(states, conv, yield_at, policy):
    if policy == "single":
        k, why = min(1, len(states)), "single"
    elif policy == "cap6":
        k, why = len(states), "converged" if conv else "cap"
    elif policy == "yield5":
        if yield_at is not None:
            k, why = yield_at - 1, "yield"
        else:
            k, why = len(states), "converged" if conv else "cap"
    else:
        raise ValueError(policy)
    return k, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="ultra", choices=["ultra", "motif", "trix"])
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=800, help="max evaluation triples per fold")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--views", default="original,T2,MIXED")
    ap.add_argument("--norm-views", default="original,T2,MIXED")
    ap.add_argument("--configs", default="A:2:0.9:single",
                    help="comma list VARIANT:s:tau:policy; policy in single,cap6,yield5")
    ap.add_argument("--repeat-folds", default="", help="folds on which the original is scored twice")
    ap.add_argument("--mem-gb", type=float, default=0.0,
                    help="cap this process's GPU memory (shared GPUs); 0 = no cap")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "paired_eval"))
    args = ap.parse_args()
    global DATA_BUILDER  # noqa: PLW0603
    device = torch.device(f"cuda:{args.gpu}")
    if args.mem_gb > 0:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2**30 / total), device)
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, 5, args.seed)
    if args.backbone == "motif":
        from schema_shift.adapters.motif_adapter import build_motif, kg_to_motif_data
        model, DATA_BUILDER = build_motif(device=device), kg_to_motif_data
        ck = "motif_3g"
    elif args.backbone == "trix":
        from schema_shift.adapters.trix_adapter import build_trix, kg_to_trix_data
        model, DATA_BUILDER = build_trix(device=device), kg_to_trix_data
        ck = "trix_entity_prediction"
    else:
        model, ck = build_model(args.ckpt, device), Path(args.ckpt).stem
    cfgs = []
    for c in args.configs.split(","):
        v, s, tau, pol = c.split(":")
        cfgs.append((v, int(s), float(tau), pol))
    views, norm_views = args.views.split(","), set(args.norm_views.split(","))
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{args.backbone}_n{args.cap}_seed{args.seed}_{args.tag}"
    rows, preds = [], {}
    print(f"[source] {kg.stats()} backbone={args.backbone} ckpt={ck}", flush=True)

    for fi in [int(x) for x in args.folds.split(",")]:
        Q = folds[fi]
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if len(sel) == 0:
            continue
        if args.cap and len(sel) > args.cap:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.cap]]
        cache: dict[tuple, tuple[str, dict]] = {}
        preds[fi] = {"queries_src": sel.clone(), "views": {}}
        bs = args.batch_size

        def emit(name, res, extra):
            preds[fi]["views"][name] = {k: v for k, v in res.items()}
            rr = (1.0 / res["ranks"].float())
            row = {"dataset": args.dataset, "backbone": args.backbone, "checkpoint": ck,
                   "fold": fi, "seed": args.seed, "view": name, "n_triples": int(len(sel)),
                   "n_queries_scored": int(res["ranks"].numel()), "mrr_scored": float(rr.mean()), **extra}
            rows.append(row)
            print(f"  [f{fi}] {name:<34} MRR {row['mrr_scored']:.4f} n={row['n_queries_scored']} "
                  + " ".join(f"{k}={v}" for k, v in extra.items()
                             if k in ("exact_recovery", "residual_mediators", "genuine_nodes_collapsed",
                                      "passes", "stop_reason", "reused_from", "seconds")), flush=True)

        def scored(name, vkg, ev, ftri, fl, extra):
            nonlocal bs
            key = (graph_hash(vkg), thash(ev), thash(ftri), thash(fl))
            if key in cache:
                src_name, res = cache[key]
                emit(name, res, {**extra, "reused_from": src_name, "graph_hash": key[0]})
                return res
            t0 = time.time()
            res, bs = do_score(model, vkg, ev, ftri, fl, device, bs)
            cache[key] = (name, res)
            emit(name, res, {**extra, "reused_from": None, "graph_hash": key[0],
                             "seconds": round(time.time() - t0, 1), "batch": bs})
            return res

        specs = []
        for v in views:
            if v == "original":
                specs.append(("original", None))
            elif v == "deleted":
                specs.append(("deleted", EvidenceDeletion(seed=args.seed, delete_relations=pool)))
            elif v == "noise":
                specs.append(("noise", MatchedStructureNoise(seed=args.seed, delete_relations=pool,
                                                             role_mode="relation_specific")))
            elif v == "T2":
                specs.append(("T2", Reification(seed=args.seed, scope="context", reify_relations=pool)))
            elif v == "ROLESHARE":
                specs.append(("ROLESHARE", Reification(seed=args.seed, scope="context",
                                                       role_mode="shared_subject", reify_relations=pool)))
            elif v == "MIXED":
                specs.append(("MIXED", MixedSchema(seed=args.seed, rewrite_relations=pool)))
            elif v == "FBCVT":
                from schema_shift.rewrites.freebase_cvt import FreebaseCVTExpansion, load_relation_names
                names = load_relation_names(Path(args.root) / "fb15k237" / "FB15k-237" / "raw")
                expandable = set(FreebaseCVTExpansion(names).expandable())
                specs.append(("FBCVT", FreebaseCVTExpansion(names, seed=args.seed,
                                                            expand_relations=sorted(expandable - set(Q)))))
            elif v == "depth2":
                specs.append(("depth2", repeated_reification(kg, pool, 2, seed=args.seed)))
            else:
                raise ValueError(v)

        for name, rw in specs:
            if rw is None:
                vkg, ev, vft = kg, sel, filter_triples
                fl = torch.zeros(len(sel), dtype=torch.bool)
                kept = {r: r for r in range(kg.num_relations)}
            else:
                view = rw.transform(kg)
                if hasattr(rw, "bind_manifest"):
                    rw.bind_manifest(view)
                rm = view.manifest.relation_map
                if not isinstance(rw, FLOORS):
                    atoms = [Atom(int(h), int(r), d) for h, r, _ in sel.tolist() for d in ("tail", "head")]
                    rep = check_answer_preservation(Index(kg), Index(view.kg), atoms,
                                                    lambda a: rw.translate_query(a, rm))
                    assert rep["status"] == "pass", rep["failures"][:2]
                vkg = view.kg
                ev = rw.map_direct_triples(sel, rm)
                assert len(ev) == len(sel)
                vft = rw.map_direct_triples(filter_triples, rm)
                drm = rw.direct_relation_map(rm)
                fl = torch.tensor([drm[int(r)][1] for r in sel[:, 1]])
                kept = dict(rm.direct)
            scored(name, vkg, ev, vft, fl, {"view_nodes": vkg.num_nodes, "view_triples": vkg.num_triples})
            if name == "original" and str(fi) in args.repeat_folds.split(","):
                t0 = time.time()
                res, bs = do_score(model, vkg, ev, vft, fl, device, bs)
                emit("original_repeat", res, {"seconds": round(time.time() - t0, 1)})
            if name not in norm_views:
                continue
            done: dict[tuple, tuple] = {}
            cmp_cache: dict[tuple, dict] = {}
            for (v, s, tau, pol) in cfgs:
                if (v, s, tau) not in done:
                    t0 = time.time()
                    done[(v, s, tau)] = (*normalize(vkg, kg, kept, v, s, tau), round(time.time() - t0, 1))
                states, conv, yield_at, tnorm = done[(v, s, tau)]
                k, why = policy_state(states, conv, yield_at, pol)
                cname = f"{name}+norm[{v}:s{s}:tau{tau:g}:{pol}]"
                if k == 0:
                    ckg, remap, fpn, coll = vkg, {r: r for r in range(vkg.num_relations)}, 0, 0
                else:
                    st = states[k - 1]
                    ckg, fpn, coll = st["kg"], st["genuine_nodes_collapsed"], sum(x["collapsed"] for x in states[:k])
                    remap = {}
                    for r in range(vkg.num_relations):
                        q, ok = r, True
                        for m in st["maps"]:
                            if q not in m:
                                ok = False; break
                            q = m[q]
                        if ok:
                            remap[r] = q
                prov = {r: remap.get(q, -1) for r, q in kept.items()}
                ck_ = (v, s, tau, k)
                if ck_ not in cmp_cache:
                    c_ = compare(kg, ckg, prov)
                    c_.pop("example_missing"); c_.pop("example_spurious")
                    cmp_cache[ck_] = c_
                cmp_ = dict(cmp_cache[ck_])
                keep = torch.tensor([int(r) in remap for r in ev[:, 1]])
                cev = ev[keep].clone()
                extra = {"variant": v, "support": s, "purity": tau, "stopping_policy": pol,
                         "passes": k, "stop_reason": why, "nodes_collapsed": coll,
                         "genuine_nodes_collapsed": fpn, "norm_seconds": tnorm,
                         "queries_dropped": int((~keep).sum()), **cmp_}
                if not len(cev):
                    rows.append({"dataset": args.dataset, "backbone": args.backbone, "fold": fi,
                                 "view": cname, "status": "no_queries_left", **extra})
                    continue
                cev[:, 1] = torch.tensor([remap[int(r)] for r in cev[:, 1]])
                fk = torch.tensor([int(r) in remap for r in vft[:, 1]])
                cft = vft[fk].clone()
                cft[:, 1] = torch.tensor([remap[int(r)] for r in cft[:, 1]])
                res = scored(cname, ckg, cev, cft, fl[keep], extra)
                preds[fi]["views"][cname] = {**res, "keep": keep}
        torch.save(preds, out_dir / f"{stem}.pt")
        (out_dir / f"{stem}.json").write_text(json.dumps({"args": vars(args), "checkpoint": ck, "rows": rows}, indent=1))
    print(f"wrote {out_dir / stem}.json", flush=True)


if __name__ == "__main__":
    main()
