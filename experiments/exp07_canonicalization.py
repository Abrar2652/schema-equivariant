"""Experiment 7 -- the canonicalization challenge.

    "If the views are provably equivalent, just normalise them and run the model."

This is the strongest objection to the whole project and it has to be answered
with a real normaliser, measured, on the settings where it should win *and* the
settings where it should not.

Views, per fold of the relation partition:

    original                   reference
    T2_reified                 uniform reification -- one motif, everywhere
    T2_reified + canon         structural canonicalization, no manifest
    T2_reified + canon@50%     only half the motifs recognised
    MIXED                      four encodings on disjoint relation slices
    MIXED + canon              the same normaliser against several motifs at once

The expected result is that canonicalization very nearly restores the original on
the uniform view -- a fresh fact node in a synthetic rewrite has no incoming
edges, exactly two outgoing ones, and a consistent relation pair, so a short
structural rule finds it. If that holds, a learned method is not justified *for
that setting*, and the interesting question becomes how far it degrades when the
graph carries several encodings at once, when recognition is partial, and
(later) when the "fact nodes" are genuine entities in a real KG.

Reported either way. If canonicalization wins everywhere, that is the finding.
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

PURITY = 0.0
MIN_SUPPORT = 2
from baselines.canonicalization import partial_canonicalize, structural_canonicalize  # noqa: E402
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
DATA_BUILDER = None  # set in main() from --backbone
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from metrics.consistency import (  # noqa: E402
    equivalent_view_consistency, paired_bootstrap_ci,
)
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.mixed import MixedSchema  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402


def score(model, view_kg, eval_view, vfilter, flipped, device, bs):
    data = DATA_BUILDER(view_kg, eval_view)
    out = score_view(model, data, eval_view, eval_view, vfilter,
                     view_kg.num_semantic_nodes, device, bs, flipped=flipped)
    return {"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
            "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])}


def rewritten_view(kg, rw, eval_src, filter_triples, validate=True):
    view = rw.transform(kg)
    if hasattr(rw, "bind_manifest"):
        rw.bind_manifest(view)
    rm = view.manifest.relation_map
    if validate:
        atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                 for d in ("tail", "head")]
        rep = check_answer_preservation(Index(kg), Index(view.kg), atoms,
                                        lambda a: rw.translate_query(a, rm))
        assert rep["status"] == "pass", rep["failures"][:2]
    ev = rw.map_direct_triples(eval_src, rm)
    vf = FilterIndex(rw.map_direct_triples(filter_triples, rm))
    drm = rw.direct_relation_map(rm)
    fl = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])
    return view.kg, ev, vf, fl, rm


def canon_view(view_kg, eval_view, view_filter_triples, rm_direct_ids, mode,
               frac=1.0, seed=0, use_boundary=False):
    """Canonicalize, then re-map BOTH the evaluation triples and the filtered set.

    Query relations are never rewritten, so they survive canonicalization as plain
    edges; we recover their new ids by matching the (head, tail) edge sets, which
    is what a deployment-time normaliser would have to do as well.

    The filtered set must be carried through the same remapping. Rebuilding it
    from the canonicalized message graph instead drops the valid/test answers, so
    true answers count as negatives and the canonicalizer looks ~2x worse than it
    is -- a harness artefact, not a result.
    """
    canon, rep = (structural_canonicalize(view_kg, use_semantic_boundary=use_boundary, purity=PURITY, min_support=MIN_SUPPORT)
                  if mode == "full"
                  else partial_canonicalize(view_kg, frac, seed=seed,
                                            use_semantic_boundary=use_boundary, purity=PURITY, min_support=MIN_SUPPORT))
    # The normaliser reports which relations it kept and their new ids. Recovering them
    # by exact edge-set matching (the first version of this function) silently dropped
    # every query whose relation lost even one edge to a collapsed genuine node -- 86% of
    # DBpedia100k's queries under the blind normaliser, 0% under the oracle, which made
    # the blind variant look like it destroyed the graph when it had removed 860 nodes.
    remap = {r: rep["kept_relation_map"][r] for r in rm_direct_ids
             if r in rep["kept_relation_map"]}
    ev = eval_view.clone()
    keep = torch.tensor([int(r) in remap for r in eval_view[:, 1]])
    ev = ev[keep]
    ev[:, 1] = torch.tensor([remap[int(r)] for r in ev[:, 1]])

    fkeep = torch.tensor([int(r) in remap for r in view_filter_triples[:, 1]])
    ftri = view_filter_triples[fkeep].clone()
    if len(ftri):
        ftri[:, 1] = torch.tensor([remap[int(r)] for r in ftri[:, 1]])
    return canon, ev, keep, FilterIndex(ftri), rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval-per-fold", type=int, default=800)
    ap.add_argument("--purity", type=float, default=0.0)
    ap.add_argument("--backbone", default="ultra", choices=["ultra", "motif", "trix"])
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--consistent-query", action="store_true", help="use the Prop. 2 consistent query-conditioning variant of ULTRA")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    global PURITY, MIN_SUPPORT
    PURITY = args.purity
    MIN_SUPPORT = args.min_support

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    global DATA_BUILDER  # noqa: PLW0603
    DATA_BUILDER = kg_to_ultra_data
    if args.backbone == "motif":
        from schema_shift.adapters.motif_adapter import build_motif, kg_to_motif_data
        model, DATA_BUILDER = build_motif(device=device), kg_to_motif_data
    elif args.backbone == "trix":
        from schema_shift.adapters.trix_adapter import build_trix, kg_to_trix_data
        model, DATA_BUILDER = build_trix(device=device), kg_to_trix_data
    elif args.consistent_query:
        from experiments.exp02_inversion_mechanism import build_variant
        from schema_shift.adapters.ultra_variants import UltraConsistentQueryRelation
        model = build_variant(UltraConsistentQueryRelation, args.ckpt, device)  # Prop. 2 fix
    else:
        model = build_model(args.ckpt, device)
    print(f"[source] {kg.stats()}", flush=True)

    pooled, pooled_top1, pooled_keep, canon_reports = {}, {}, {}, []
    for fi, Q in enumerate(folds):
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if len(sel) == 0:
            continue
        if args.max_eval_per_fold and len(sel) > args.max_eval_per_fold:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval_per_fold]]

        results = {}
        t0 = time.time()
        results["original"] = score(model, kg, sel, FilterIndex(filter_triples),
                                    torch.zeros(len(sel), dtype=torch.bool),
                                    device, args.batch_size)

        for tag, rw in [("T2_reified", Reification(seed=args.seed, scope="context",
                                                   reify_relations=pool)),
                        ("MIXED", MixedSchema(seed=args.seed, rewrite_relations=pool))]:
            vkg, ev, vf, fl, rm = rewritten_view(kg, rw, sel, filter_triples)
            view_filter_triples = rw.map_direct_triples(filter_triples, rm)
            results[tag] = score(model, vkg, ev, vf, fl, device, args.batch_size)
            for cname, mode, frac, ub in [
                    (f"{tag}+canon", "full", 1.0, False),
                    (f"{tag}+canon@50", "partial", 0.5, False),
                    (f"{tag}+canonORACLE", "full", 1.0, True)]:
                ckg, cev, keep, cfilter, rep = canon_view(
                    vkg, ev, view_filter_triples, list(rm.direct.values()),
                    mode, frac, seed=args.seed, use_boundary=ub)
                rep.update({"fold": fi, "view": cname,
                            "eval_kept": int(keep.sum()), "eval_total": int(len(ev))})
                canon_reports.append(rep)
                if keep.sum() == 0:
                    continue
                results[cname] = score(model, ckg, cev, cfilter,
                                       fl[keep], device, args.batch_size)
                results[cname]["keep"] = keep

        for name, res in results.items():
            pooled.setdefault(name, []).append(res["ranks"])
            pooled_top1.setdefault(name, []).append(res["top1"])
            # a canonicalized view may drop queries whose relation it damaged; keep the mask so
            # the pooled comparison is made on the SAME queries as the original (paired), and
            # the number of dropped queries is itself reported
            k = res.get("keep")
            kk = torch.cat([k, k]) if k is not None else torch.ones(res["ranks"].numel(), dtype=torch.bool)
            pooled_keep.setdefault(name, []).append(kk)
        print(f"[fold {fi}] n={len(sel)} " +
              "  ".join(f"{k}={ranking_metrics(v['ranks'])['mrr']:.4f}"
                        for k, v in results.items()) +
              f"  ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== pooled ===")
    base_r = torch.cat(pooled["original"]); base_t1 = torch.cat(pooled_top1["original"])
    base_mrr = ranking_metrics(base_r)["mrr"]
    summary = {}
    for name in pooled:
        r = torch.cat(pooled[name]); m = ranking_metrics(r); m["view"] = name
        if name != "original":
            keep = torch.cat(pooled_keep[name])
            base_sub = base_r[keep]  # the original, restricted to the queries this view kept
            base_mrr_sub = ranking_metrics(base_sub)["mrr"]
            m["original_mrr_on_same_queries"] = base_mrr_sub
            m["rel_drop_pct"] = 100 * (1 - m["mrr"] / base_mrr_sub)
            m["queries_dropped"] = int((~keep).sum())
            m["evc"] = equivalent_view_consistency(base_t1[keep], torch.cat(pooled_top1[name]))
            m.update(paired_bootstrap_ci(base_sub, r, seed=args.seed))
        summary[name] = m
        print(f"  {name:<22} MRR {m['mrr']:.4f}  H@10 {m['hits@10']:.4f}  "
              f"EVC {m.get('evc', float('nan')):.3f}  drop {m.get('rel_drop_pct', 0):+.1f}%"
              f"  n={m['n']}" + (f"  (orig on same queries {m['original_mrr_on_same_queries']:.4f}; "
                                  f"dropped {m['queries_dropped']})" if name != "original" else ""))

    from baselines import canonicalization as _c
    import inspect as _i
    motifs = "2motif" if "path" in _i.signature(_c.structural_canonicalize).parameters["motifs"].default else "1motif"
    ptag = (f"_purity{args.purity:g}" if args.purity > 0 else "") + ("_cqr" if args.consistent_query else "") + (f"_{args.backbone}" if args.backbone != "ultra" else "") + (f"_support{args.min_support}" if args.min_support != 2 else "")
    out = Path(args.out) / f"{args.dataset}_canon_kfold{args.folds}_{motifs}{ptag}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "checkpoint": args.ckpt,
                               "pooled": summary, "canon_reports": canon_reports},
                              indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
