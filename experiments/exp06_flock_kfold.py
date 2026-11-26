"""Experiment 6 -- FLOCK under the same schema rewrites.

FLOCK (ICLR 2026) is the conceptual base paper. Its claim is that KGFMs are *too*
invariant: deterministic node-relation equivariance forces structurally isomorphic
relations to share a representation even when they are semantically opposite, so
FLOCK breaks that symmetry with structured randomness (random walks) and thereby
solves PETALS, which ULTRA/TRIX/MOTIF cannot.

Our claim is the dual: KGFMs are *not invariant enough* -- structurally different
encodings of identical knowledge get different answers. The prediction that
follows is uncomfortable for the base paper and is what this script tests:

    the mechanism that lets FLOCK separate structurally-identical-but-
    semantically-distinct relations is the same mechanism that separates
    semantically-identical-but-structurally-distinct encodings, so FLOCK should
    be *worse* than ULTRA under schema rewrites, not better.

Two controls are mandatory here and are not needed for ULTRA:

* **Stochastic floor.** FLOCK samples walks, so scoring the same view twice
  already changes the top-1 answer. Cross-view EVC is meaningless without the
  within-view floor `EVC(original, original with a different sampling seed)`.
  Anything at that floor is sampling noise, not schema sensitivity.
* **Walk-budget matching.** FLOCK picks its walk count from graph size, and
  reification inflates graph size. We hold `walk_num` fixed (isolates schema)
  and optionally rescale it per view (hands the rewritten view more compute --
  degradation that survives this is the stronger result).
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

from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp05_kfold import FLOOR_REWRITES, stratified_folds  # noqa: E402
from metrics.consistency import (  # noqa: E402
    equivalent_view_consistency, paired_bootstrap_ci, prediction_distribution_drift,
)
from schema_shift.adapters.flock_adapter import (  # noqa: E402
    build_flock, kg_to_flock_data, scaled_walk_num, score_view_flock,
)
from schema_shift.adapters.ultra_adapter import FilterIndex, ranking_metrics  # noqa: E402
from schema_shift.rewrites.ablation import EvidenceDeletion, MatchedStructureNoise  # noqa: E402
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.inverse import RelationInversion  # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402

# FLOCK pretrains on FB15k-237 / WN18RR / CoDEx-Medium; these are its reference sizes
REF_NODES, REF_EDGES = 20000.0, 400000.0


def run_one(model, kg, eval_src, filter_triples, rewrite, device, bs, n_pdd, seed):
    if rewrite is None:
        view_kg, eval_view = kg, eval_src
        vfilter = FilterIndex(filter_triples)
        flipped = torch.zeros(len(eval_src), dtype=torch.bool)
        status = "identity"
    else:
        view = rewrite.transform(kg)
        if hasattr(rewrite, "bind_manifest"):
            rewrite.bind_manifest(view)
        view_kg, rm = view.kg, view.manifest.relation_map
        if isinstance(rewrite, FLOOR_REWRITES):
            status = "floor-control"
        else:
            atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                     for d in ("tail", "head")]
            rep = check_answer_preservation(Index(kg), Index(view_kg), atoms,
                                            lambda a: rewrite.translate_query(a, rm))
            if rep["status"] != "pass":
                return None, {"validator": "fail", "num_violated": rep["num_violated"]}
            status = "pass"
        eval_view = rewrite.map_direct_triples(eval_src, rm)
        vfilter = FilterIndex(rewrite.map_direct_triples(filter_triples, rm))
        drm = rewrite.direct_relation_map(rm)
        flipped = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])

    data = kg_to_flock_data(view_kg, eval_view, device=device)
    out = score_view_flock(model, data, eval_view, eval_view, vfilter,
                           view_kg.num_semantic_nodes, device, bs,
                           keep_scores=False, flipped=flipped, seed=seed)
    sub = score_view_flock(model, data, eval_view[:n_pdd], eval_view[:n_pdd], vfilter,
                           view_kg.num_semantic_nodes, device, bs,
                           keep_scores=True, flipped=flipped[:n_pdd], seed=seed)
    return ({"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
             "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]),
             "scores": torch.cat([sub["sem_tail_scores"], sub["sem_head_scores"]])},
            {"validator": status, "num_nodes": view_kg.num_nodes,
             "num_relations": view_kg.num_relations,
             "walk_num_used": model.N if hasattr(model, "N") else None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "flock" / "checkpoints" / "flock_entity.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval-per-fold", type=int, default=200)
    ap.add_argument("--walk-num", type=int, default=16)
    ap.add_argument("--test-samples", type=int, default=16)
    ap.add_argument("--scale-walks", action="store_true",
                    help="rescale walk_num per view by FLOCK's size rule (control)")
    ap.add_argument("--only-folds", default="", help="comma list of fold indices to run (default all)")
    ap.add_argument("--views", default="", help="comma list of view names to run (default all)")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    model = build_flock(args.ckpt, device, walk_num=args.walk_num,
                        test_samples=args.test_samples)
    print(f"[source] {kg.stats()}", flush=True)
    print(f"[flock] walk_num={args.walk_num} test_samples={args.test_samples} "
          f"scale_walks={args.scale_walks}", flush=True)

    pooled, pooled_top1 = {}, {}
    per_fold = []
    only = {int(x) for x in args.only_folds.split(",") if x != ""}
    keep_views = {v for v in args.views.split(",") if v != ""}
    for fi, Q in enumerate(folds):
        if only and fi not in only:
            continue
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if len(sel) == 0:
            continue
        if args.max_eval_per_fold and len(sel) > args.max_eval_per_fold:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval_per_fold]]
        n_pdd = min(128, len(sel))
        views = [
            ("original", None, args.seed),
            # stochastic floor: identical view, different sampling seed
            ("original_reseeded", None, args.seed + 1000),
            ("C0_renaming", RelationPermutation(seed=args.seed), args.seed),
            ("C1_inversion", RelationInversion(seed=args.seed, fraction=1.0), args.seed),
            ("FLOOR_deleted", EvidenceDeletion(seed=args.seed, delete_relations=pool), args.seed),
            ("FLOOR_noise", MatchedStructureNoise(seed=args.seed, delete_relations=pool), args.seed),
            ("T2_reified", Reification(seed=args.seed, scope="context",
                                       reify_relations=pool), args.seed),
        ]
        if keep_views:
            views = [v for v in views if v[0] in keep_views]
        base = None
        for name, rw, vseed in views:
            t0 = time.time()
            if args.scale_walks and rw is not None:
                probe = rw.transform(kg).kg
                model.N = scaled_walk_num(probe, args.walk_num, REF_NODES, REF_EDGES)
            res, st = run_one(model, kg, sel, filter_triples, rw, device,
                              args.batch_size, n_pdd, vseed)
            if res is None:
                per_fold.append({"fold": fi, "view": name, **st}); continue
            m = ranking_metrics(res["ranks"])
            m.update({"fold": fi, "view": name, "n_triples": int(len(sel)),
                      "seconds": round(time.time() - t0, 1), **st})
            if base is None:
                base = res
            else:
                m["evc"] = equivalent_view_consistency(base["top1"], res["top1"])
                m["pdd_js"] = prediction_distribution_drift(base["scores"], res["scores"])
            per_fold.append(m)
            pooled.setdefault(name, []).append(res["ranks"])
            pooled_top1.setdefault(name, []).append(res["top1"])
            print(f"[fold {fi} {name:<18}] n={len(sel):>4} MRR {m['mrr']:.4f} "
                  f"EVC {m.get('evc', float('nan')):.3f} ({m['seconds']}s)", flush=True)

    base_r = torch.cat(pooled["original"]); base_t1 = torch.cat(pooled_top1["original"])
    base_mrr = ranking_metrics(base_r)["mrr"]
    summary = {}
    print("\n=== FLOCK pooled ===")
    for name in pooled:
        r = torch.cat(pooled[name]); m = ranking_metrics(r); m["view"] = name
        if name != "original":
            m["evc"] = equivalent_view_consistency(base_t1, torch.cat(pooled_top1[name]))
            m["rel_drop_pct"] = 100 * (1 - m["mrr"] / base_mrr)
            m.update(paired_bootstrap_ci(base_r, r, seed=args.seed))
        summary[name] = m
        print(f"  {name:<18} MRR {m['mrr']:.4f}  H@10 {m['hits@10']:.4f}  "
              f"EVC {m.get('evc', float('nan')):.3f}  "
              f"drop {m.get('rel_drop_pct', 0):+.1f}%  n={m['n']}")
    floor = summary.get("original_reseeded", {}).get("evc")
    if floor is not None:
        print(f"\n  stochastic floor: EVC(original, original@another seed) = {floor:.3f}")
        print("  -> any cross-view EVC at or above this is indistinguishable from "
              "FLOCK's own sampling noise.")

    tag = "scaledwalks" if args.scale_walks else f"n{args.walk_num}"
    if only: tag += "_folds" + "-".join(str(i) for i in sorted(only))
    if keep_views: tag += f"_v{len(keep_views)}"
    out = Path(args.out) / f"{args.dataset}_flock_kfold{args.folds}_{tag}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "model": "flock",
                               "walk_num": args.walk_num,
                               "test_samples": args.test_samples,
                               "scale_walks": args.scale_walks,
                               "stochastic_floor_evc": floor,
                               "pooled": summary, "per_fold": per_fold}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
