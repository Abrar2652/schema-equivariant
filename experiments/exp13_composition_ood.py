"""Experiment 13 -- compositional generalisation, with the baseline that could kill it.

The central question: does invariance learned on primitive rewrites
transfer to *unseen compositions* of those primitives? Train on depth-1
reification; test on depth-2 and depth-3, where one original edge spans 4 and 8
graph hops through mediators the model has never seen stacked.

The honest baseline here is not "no canonicalization". A structural normaliser
built for the depth-1 motif can simply be **iterated to a fixed point**, and a
reader will do exactly that. So every composed view is reported three ways:

    raw                 the composed graph as-is
    canon x1            one pass of the depth-1 normaliser (the motif it knows)
    canon x fixed-point iterate until nothing changes

If the learned method only beats `canon x1`, composition is not its niche either.
It has to beat the fixed point, or match it without needing to know the motif.

Every view is validated for exact answer preservation, and the query relations
are never rewritten, so the query is atomic at every depth.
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

from baselines.canonicalization import structural_canonicalize  # noqa: E402
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from experiments.exp11_schema_training import ViewBundle, train  # noqa: E402
from metrics.consistency import equivalent_view_consistency, paired_bootstrap_ci  # noqa: E402
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.compose import repeated_reification  # noqa: E402
from schema_shift.rewrites.ablation import MatchedStructureNoise  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402


def canon_fixed_point(kg, max_iter: int = 6, min_support: int = 2, stop_yield: float = 0.0, purity: float = 0.0):
    """Iterate the depth-1 normaliser until the graph stops changing.

    ``stop_yield`` > 0 adds a blind stopping rule: a pass that collapses fewer than
    ``stop_yield`` times what the previous pass collapsed is treated as noise
    (false positives on genuine motif-shaped nodes) and discarded. Stripping a
    composition level collapses ~5e5 nodes on DBpedia100k; a false-positive pass
    collapses ~4e3, so the rule separates them by two orders of magnitude.
    """
    cur, passes, maps, prev = kg, 0, [], None
    while passes < max_iter:
        nxt, rep = structural_canonicalize(cur, min_support=min_support, purity=purity)
        passes += 1
        if rep["collapsed_nodes"] == 0:
            maps.append(rep["kept_relation_map"])
            break
        if stop_yield > 0 and prev is not None and rep["collapsed_nodes"] < stop_yield * prev:
            break  # low-yield pass: discard it, keep the previous graph
        maps.append(rep["kept_relation_map"])
        prev = rep["collapsed_nodes"]
        cur = nxt
    # compose the kept-relation maps across passes
    composed = {}
    for r in range(kg.num_relations):
        cur_r, ok = r, True
        for m in maps:
            if cur_r not in m:
                ok = False; break
            cur_r = m[cur_r]
        if ok:
            composed[r] = cur_r
    return cur, composed, passes


def score_canon(model, view_kg, eval_view, view_filter_triples, device, bs, passes, stop_yield=0.0, purity=0.0, min_support=2):
    """Score a view after `passes` normaliser applications (0 = raw, -1 = fixed point)."""
    if passes == 0:
        ckg, remap = view_kg, {r: r for r in range(view_kg.num_relations)}
    elif passes == -1:
        ckg, remap, _ = canon_fixed_point(view_kg, min_support=min_support, stop_yield=stop_yield, purity=purity)
    else:
        ckg, rep = structural_canonicalize(view_kg, min_support=min_support, purity=purity)
        remap = rep["kept_relation_map"]
    keep = torch.tensor([int(r) in remap for r in eval_view[:, 1]])
    ev = eval_view[keep].clone()
    if not len(ev):
        return None
    ev[:, 1] = torch.tensor([remap[int(r)] for r in ev[:, 1]])
    fk = torch.tensor([int(r) in remap for r in view_filter_triples[:, 1]])
    ft = view_filter_triples[fk].clone()
    ft[:, 1] = torch.tensor([remap[int(r)] for r in ft[:, 1]])
    out = score_view(model, kg_to_ultra_data(ckg, ev), ev, ev, FilterIndex(ft),
                     ckg.num_semantic_nodes, device, bs)
    return {"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
            "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]),
            "keep": keep, "nodes": ckg.num_nodes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-eval", type=int, default=600)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--configs", default="aug,pc_neg",
                    help="which trained configs to run; 'pc' isolates the consistency term from the negatives")
    ap.add_argument("--stop-yield", type=float, default=0.0,
                    help="fixed-point stopping rule: discard a pass collapsing < this fraction of the previous pass")
    ap.add_argument("--min-support", type=int, default=2, help="normaliser support threshold")
    ap.add_argument("--purity", type=float, default=0.0,
                    help="relation-purity acceptance rule for the normaliser (0 = off)")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    Q = folds[args.fold]
    pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    train_src = kg.triples[torch.isin(kg.triples[:, 1], torch.tensor(Q))]
    sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
    if args.max_eval and len(sel) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval]]
    print(f"[source] {kg.stats()}")
    print(f"[fold {args.fold}] {len(Q)} query relations, {len(pool)} rewritten, "
          f"{len(sel)} eval triples", flush=True)

    mk = lambda n, rw: ViewBundle(n, kg, rw, train_src, sel, filter_triples).to(device)  # noqa: E731
    # training: original + depth-1 only
    seen = [mk("original", None),
            mk("depth1", Reification(seed=args.seed, scope="context", reify_relations=pool))]
    corrupted = mk("CORRUPT_noise", MatchedStructureNoise(seed=args.seed + 7, delete_relations=pool))
    # evaluation: depth 1..D, depth >= 2 never seen in training
    depth_views = {d: mk(f"depth{d}", repeated_reification(kg, pool, d, seed=args.seed))
                   for d in range(1, args.max_depth + 1)}
    src_filter = FilterIndex(filter_triples)
    ns = kg.num_semantic_nodes

    CONFIGS = {"aug": {"qa": 1.0, "qa_views": 1.0},
               "pc": {"qa": 1.0, "qa_views": 1.0, "pred": 1.0},
               "pc_neg": {"qa": 1.0, "qa_views": 1.0, "pred": 1.0, "neg": 1.0}}
    models = {"zeroshot": build_model(args.ckpt, device)}
    for name in [c for c in args.configs.split(",") if c]:
        w = CONFIGS[name]
        print(f"  [{name}] training {args.steps} steps on original + depth-1", flush=True)
        m = build_model(args.ckpt, device)
        m, _ = train(m, seen, corrupted if w.get("neg") else None, train_src, src_filter,
                     ns, w, device, args.steps, args.batch_size, args.lr, log_every=0)
        models[name] = m

    records = {}
    print("\n=== MRR / EVC by depth (rows: model or normaliser; depth>=2 unseen) ===")
    hdr = f"| {'method':<22} | {'original':>9} | " + " | ".join(f"{'depth'+str(d):>13}" for d in depth_views) + " |"
    print(hdr)
    ranks = {}
    for mname, model in models.items():
        base = score_view(model, seen[0].data, seen[0].eval, seen[0].eval, seen[0].filter,
                          ns, device, args.eval_batch_size)
        base_t1 = torch.cat([base["sem_tail_top1"], base["sem_head_top1"]])
        base_r = torch.cat([base["sem_tail_rank"], base["sem_head_rank"]])
        row = {"original": ranking_metrics(base_r)["mrr"]}
        cells = [f"{row['original']:>9.4f}"]
        for d, b in depth_views.items():
            out = score_view(model, b.data, b.eval, b.eval, b.filter, ns, device,
                             args.eval_batch_size)
            r = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
            t1 = torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])
            row[f"depth{d}"] = {"mrr": ranking_metrics(r)["mrr"],
                                "evc": equivalent_view_consistency(base_t1, t1)}
            ranks[(mname, d)] = r
            cells.append(f"{row[f'depth{d}']['mrr']:.4f}/{row[f'depth{d}']['evc']:.2f}")
        records[mname] = row
        print(f"| {mname:<22} | " + " | ".join(f"{c:>13}" for c in cells) + " |", flush=True)

    # canonicalization baselines on the zero-shot model
    zs = models["zeroshot"]
    fp_label = "canon fixed-pt (zero-shot)" if args.stop_yield <= 0 else f"canon fixed-pt/yield{args.stop_yield:g} (zero-shot)"
    if args.purity > 0:
        fp_label = f"canon fixed-pt/purity{args.purity:g} (zero-shot)"
    if args.min_support != 2:
        fp_label = fp_label.replace(" (zero-shot)", f"/support{args.min_support} (zero-shot)")
    for label, passes in [("canon x1 (zero-shot)", 1), (fp_label, -1)]:
        row, cells = {}, [f"{'-':>9}"]
        for d, b in depth_views.items():
            vft = b.filter  # need view-space filter triples: rebuild from bundle
            # ViewBundle keeps a FilterIndex, not the triples; recompute from its kg + eval
            res = score_canon(zs, b.kg, b.eval, _filter_triples_of(b), device,
                              args.eval_batch_size, passes, args.stop_yield, args.purity, args.min_support)
            if res is None:
                cells.append(f"{'n/a':>13}"); row[f"depth{d}"] = None; continue
            kk = torch.cat([res["keep"], res["keep"]])
            zs_base = score_view(zs, seen[0].data, seen[0].eval[res["keep"]],
                                 seen[0].eval[res["keep"]], seen[0].filter, ns, device,
                                 args.eval_batch_size)
            zb_t1 = torch.cat([zs_base["sem_tail_top1"], zs_base["sem_head_top1"]])
            m = ranking_metrics(res["ranks"])["mrr"]
            e = equivalent_view_consistency(zb_t1, res["top1"])
            row[f"depth{d}"] = {"mrr": m, "evc": e, "nodes_after": res["nodes"],
                                "eval_kept": int(res["keep"].sum())}
            ranks[(label, d)] = res["ranks"]
            cells.append(f"{m:.4f}/{e:.2f}")
        records[label] = row
        print(f"| {label:<22} | " + " | ".join(f"{c:>13}" for c in cells) + " |", flush=True)

    print()
    for d in depth_views:
        if ("pc_neg", d) in ranks and ("aug", d) in ranks:
            ci = paired_bootstrap_ci(ranks[("aug", d)], ranks[("pc_neg", d)], seed=args.seed)
            print(f"  depth {d}: pc_neg - aug = {ci['delta_mrr']:+.4f} "
                  f"[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]")

    tag = "" if args.configs == "aug,pc_neg" else "_" + (args.configs.replace(",", "+") or "canononly")
    if args.stop_yield > 0:
        tag += f"_yield{args.stop_yield:g}"
    if args.purity > 0:
        tag += f"_purity{args.purity:g}"
    if args.min_support != 2:
        tag += f"_support{args.min_support}"
    out = Path(args.out) / f"{args.dataset}_composition_fold{args.fold}_seed{args.seed}{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "fold": args.fold,
                               "steps": args.steps, "records": records}, indent=2))
    print(f"\nwrote {out}")


def _filter_triples_of(bundle):
    """Reconstruct view-space filter triples from a ViewBundle's FilterIndex."""
    rows = []
    for (h, r), ts in bundle.filter.tails.items():
        for t in ts:
            rows.append((h, r, t))
    return torch.tensor(rows, dtype=torch.long) if rows else torch.zeros((0, 3), dtype=torch.long)


if __name__ == "__main__":
    main()
