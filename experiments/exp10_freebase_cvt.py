"""Experiment 10 -- a real dual encoding: Freebase CVT vs FB15k-237's collapsed form.

Both views here are attested. Freebase stored compound facts through CVT mediator
nodes; FB15k-237 ships them collapsed into single dotted relations. 144 of its 237
relations (61%) carry that join in their name, so the expansion restores real
modelling rather than inventing a rewrite.

Protocol is the K-fold relation partition, restricted to expandable relations:
query relations stay collapsed, the background is expanded, so the query is a
single hop and the answer universe is unchanged.

Two comparisons that only this dataset can give:

* **against the synthetic rewrite** -- is the real encoding as damaging as our
  T2 reification of the same relations? If yes, the synthetic benchmark is
  measuring the real phenomenon.
* **against the canonicalizer** -- it recovers our synthetic rewrite exactly.
  Here the mediators are genuine Freebase entities, so what it recovers and what
  it destroys are both real.

Note: FB15k-237 is in ULTRA's and FLOCK's pretraining mixture, in the collapsed
form. This is therefore NOT a zero-shot setting, and must be labelled so. It is a
stronger statement rather than a weaker one -- the model fails on data it has
already been trained on, written the way its own source wrote it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from baselines.canonicalization import partial_canonicalize, structural_canonicalize  # noqa: E402
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from metrics.consistency import (  # noqa: E402
    equivalent_view_consistency, paired_bootstrap_ci,
)
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.rewrites.ablation import EvidenceDeletion, MatchedStructureNoise  # noqa: E402
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.freebase_cvt import FreebaseCVTExpansion, load_relation_names  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402

FLOORS = (EvidenceDeletion, MatchedStructureNoise)


def run(model, kg, eval_src, filter_triples, rw, device, bs):
    if rw is None:
        vkg, ev, vf = kg, eval_src, FilterIndex(filter_triples)
        fl = torch.zeros(len(eval_src), dtype=torch.bool)
    else:
        view = rw.transform(kg)
        if hasattr(rw, "bind_manifest"):
            rw.bind_manifest(view)
        vkg, rm = view.kg, view.manifest.relation_map
        if not isinstance(rw, FLOORS):
            atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                     for d in ("tail", "head")]
            rep = check_answer_preservation(Index(kg), Index(vkg), atoms,
                                            lambda a: rw.translate_query(a, rm))
            if rep["status"] != "pass":
                return None, {"validator": "fail", "num_violated": rep["num_violated"]}
        ev = rw.map_direct_triples(eval_src, rm)
        vf = FilterIndex(rw.map_direct_triples(filter_triples, rm))
        drm = rw.direct_relation_map(rm)
        fl = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])
    data = kg_to_ultra_data(vkg, ev)
    out = score_view(model, data, ev, ev, vf, vkg.num_semantic_nodes, device, bs, flipped=fl)
    return ({"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
             "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])},
            {"num_nodes": vkg.num_nodes, "num_relations": vkg.num_relations})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--raw", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"
                                         / "fb15k237" / "FB15k-237" / "raw"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval-per-fold", type=int, default=600)
    ap.add_argument("--purity", type=float, default=0.0)
    ap.add_argument("--motifs", default="reification,path",
                    help="motif library for the normalizer (reification-only on the real expansion)")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg("FB15k237", args.root)
    names = load_relation_names(args.raw)
    assert len(names) == kg.num_relations, (len(names), kg.num_relations)
    probe = FreebaseCVTExpansion(names, seed=args.seed)
    expandable = set(probe.expandable())
    print(f"[source] {kg.stats()}")
    print(f"[freebase] {len(expandable)}/{kg.num_relations} relations are collapsed CVT "
          f"paths ({100*len(expandable)/kg.num_relations:.0f}%)", flush=True)
    print("[note] FB15k-237 is in ULTRA's pretraining mixture, in the collapsed form; "
          "this is NOT zero-shot", flush=True)

    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    model = build_model(args.ckpt, device)
    pooled, pooled_top1 = {}, {}

    for fi, Q in enumerate(folds):
        # only expandable background relations are rewritten, so the comparison
        # against the synthetic rewrite is on exactly the same relation set
        pool = sorted(expandable - set(Q))
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if len(sel) == 0 or not pool:
            continue
        if args.max_eval_per_fold and len(sel) > args.max_eval_per_fold:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval_per_fold]]

        views = [
            ("original_collapsed", None),
            ("REAL_cvt_expanded", FreebaseCVTExpansion(names, seed=args.seed,
                                                       expand_relations=pool)),
            ("SYNTH_reified", Reification(seed=args.seed, scope="context",
                                          reify_relations=pool)),
            ("FLOOR_deleted", EvidenceDeletion(seed=args.seed, delete_relations=pool)),
            ("FLOOR_noise", MatchedStructureNoise(seed=args.seed, delete_relations=pool)),
        ]
        t0 = time.time()
        line = []
        for name, rw in views:
            res, st = run(model, kg, sel, filter_triples, rw, device, args.batch_size)
            if res is None:
                print(f"[fold {fi} {name}] VALIDATOR FAIL {st}", flush=True); continue
            pooled.setdefault(name, []).append(res["ranks"])
            pooled_top1.setdefault(name, []).append(res["top1"])
            line.append(f"{name}={ranking_metrics(res['ranks'])['mrr']:.4f}")
            # the question Experiment 7 answered for synthetic rewrites, asked of the REAL one:
            # does a blind structural normaliser recover Freebase's own mediator encoding?
            if name == "REAL_cvt_expanded":
                view = rw.transform(kg); rm = view.manifest.relation_map
                ev = rw.map_direct_triples(sel, rm)
                vft = rw.map_direct_triples(filter_triples, rm)
                for cname, fn in [("REAL_cvt+canon", lambda k: structural_canonicalize(k, purity=args.purity, motifs=tuple(args.motifs.split(",")))),
                                  ("REAL_cvt+canon@50", lambda k: partial_canonicalize(k, 0.5, seed=args.seed, purity=args.purity))]:
                    ckg, rep = fn(view.kg)
                    remap = rep["kept_relation_map"]
                    keep = torch.tensor([int(r) in remap for r in ev[:, 1]])
                    cev = ev[keep].clone(); cev[:, 1] = torch.tensor([remap[int(r)] for r in cev[:, 1]])
                    fk = torch.tensor([int(r) in remap for r in vft[:, 1]])
                    cft = vft[fk].clone(); cft[:, 1] = torch.tensor([remap[int(r)] for r in cft[:, 1]])
                    out = score_view(model, kg_to_ultra_data(ckg, cev), cev, cev, FilterIndex(cft),
                                     ckg.num_semantic_nodes, device, args.batch_size)
                    r_ = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
                    t_ = torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])
                    assert int(keep.sum()) == len(ev), "query relations must survive canonicalization"
                    pooled.setdefault(cname, []).append(r_); pooled_top1.setdefault(cname, []).append(t_)
                    line.append(f"{cname}={ranking_metrics(r_)['mrr']:.4f}(collapsed {rep['collapsed_nodes']})")
        print(f"[fold {fi}] n={len(sel)} pool={len(pool)}  " + "  ".join(line)
              + f"  ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== pooled ===")
    base_r = torch.cat(pooled["original_collapsed"])
    base_t1 = torch.cat(pooled_top1["original_collapsed"])
    base_mrr = ranking_metrics(base_r)["mrr"]
    summary = {}
    for name in pooled:
        r = torch.cat(pooled[name]); m = ranking_metrics(r); m["view"] = name
        if name != "original_collapsed":
            m["evc"] = equivalent_view_consistency(base_t1, torch.cat(pooled_top1[name]))
            m["rel_drop_pct"] = 100 * (1 - m["mrr"] / base_mrr)
            m.update(paired_bootstrap_ci(base_r, r, seed=args.seed))
        summary[name] = m
        print(f"  {name:<20} MRR {m['mrr']:.4f}  H@1 {m['hits@1']:.4f}  "
              f"H@10 {m['hits@10']:.4f}  EVC {m.get('evc', float('nan')):.3f}  "
              f"drop {m.get('rel_drop_pct', 0):+.1f}%  n={m['n']}")

    real = summary.get("REAL_cvt_expanded", {}).get("rel_drop_pct")
    synth = summary.get("SYNTH_reified", {}).get("rel_drop_pct")
    if real is not None and synth is not None:
        print(f"\n  real CVT expansion costs {real:+.1f}%, our synthetic reification of the "
              f"same relations costs {synth:+.1f}%")
        print("  -> the synthetic benchmark is measuring the same phenomenon as the real one"
              if abs(real - synth) < 0.5 * max(abs(real), abs(synth), 1e-9)
              else "  -> the two differ materially; the synthetic rewrite is NOT a proxy for the real one")

    ptag = f"_purity{args.purity:g}" if args.purity > 0 else ""
    ptag += "" if args.motifs == "reification,path" else "_motifs-" + args.motifs.replace(",", "+")
    out = Path(args.out) / f"FB15k237_freebase_cvt_canon{ptag}_kfold{args.folds}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": "FB15k237", "note": "in ULTRA pretraining mixture",
                               "num_collapsed_relations": len(expandable),
                               "num_relations": kg.num_relations,
                               "pooled": summary}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
