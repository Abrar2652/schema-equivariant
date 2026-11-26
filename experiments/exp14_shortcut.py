"""Experiment 14 -- non-destructive normalisation vs destructive canonicalization.

`shortcut_augment` adds the collapsed edge and keeps the mediator; `structural_canonicalize`
deletes the mediator. On a rewritten graph they should tie. On an untouched graph the destructive
one damages genuine entities (Experiment 12: neutral only because damage and densification cancel);
the additive one cannot damage anything. And on a composed graph the additive one can be applied
again without having destroyed the evidence the second pass needs.

Views (fold-partitioned where applicable), each scored raw / +canon / +shortcut:
    rewritten:  T2 uniform, MIXED, depth-2 composition
    untouched:  the original graph itself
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

from baselines.canonicalization import shortcut_augment, structural_canonicalize  # noqa: E402
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from experiments.exp07_canonicalization import rewritten_view  # noqa: E402
from metrics.consistency import equivalent_view_consistency, paired_bootstrap_ci  # noqa: E402
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.compose import repeated_reification  # noqa: E402
from schema_shift.rewrites.mixed import MixedSchema  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402


def score_with(model, kg, ev, ftrip, remap, device, bs, flipped=None):
    keep = torch.tensor([int(r) in remap for r in ev[:, 1]])
    e = ev[keep].clone(); e[:, 1] = torch.tensor([remap[int(r)] for r in e[:, 1]])
    fk = torch.tensor([int(r) in remap for r in ftrip[:, 1]])
    f = ftrip[fk].clone(); f[:, 1] = torch.tensor([remap[int(r)] for r in f[:, 1]])
    fl = None if flipped is None else flipped[keep]
    out = score_view(model, kg_to_ultra_data(kg, e), e, e, FilterIndex(f),
                     kg.num_semantic_nodes, device, bs, flipped=fl)
    return {"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
            "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]), "keep": keep}


def three_ways(model, vkg, ev, ftrip, device, bs, flipped=None, passes=1):
    ident = {r: r for r in range(vkg.num_relations)}
    res = {"raw": score_with(model, vkg, ev, ftrip, ident, device, bs, flipped)}
    ckg, rep = vkg, None
    for _ in range(passes):
        ckg, rep = structural_canonicalize(ckg)
    # compose kept maps across passes by re-deriving from the final report chain is messy;
    # for passes==1 use the report directly, for >1 recompute via repeated application
    if passes == 1:
        cmap = rep["kept_relation_map"]
    else:
        cur, cmap = vkg, ident
        for _ in range(passes):
            cur, r_ = structural_canonicalize(cur)
            cmap = {k: r_["kept_relation_map"][v] for k, v in cmap.items()
                    if v in r_["kept_relation_map"]}
        ckg = cur
    res["canon"] = score_with(model, ckg, ev, ftrip, cmap, device, bs, flipped)
    skg = vkg
    for _ in range(passes):
        skg, srep = shortcut_augment(skg)
    res["shortcut"] = score_with(model, skg, ev, ftrip, ident, device, bs, flipped)
    res["_nodes"] = {"raw": vkg.num_nodes, "canon": ckg.num_nodes, "shortcut": skg.num_nodes}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval-per-fold", type=int, default=600)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    model = build_model(args.ckpt, device)
    print(f"[source] {kg.stats()}", flush=True)

    pooled: dict[str, dict[str, list]] = {}
    base_pool: dict[str, list] = {"ranks": [], "top1": []}
    for fi, Q in enumerate(folds):
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if not len(sel):
            continue
        if args.max_eval_per_fold and len(sel) > args.max_eval_per_fold:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval_per_fold]]
        t0 = time.time()
        base = score_with(model, kg, sel, filter_triples,
                          {r: r for r in range(kg.num_relations)}, device, args.batch_size)
        base_pool["ranks"].append(base["ranks"]); base_pool["top1"].append(base["top1"])

        settings = [
            ("UNTOUCHED", None, 1),
            ("T2_uniform", Reification(seed=args.seed, scope="context", reify_relations=pool), 1),
            ("MIXED", MixedSchema(seed=args.seed, rewrite_relations=pool), 1),
            ("DEPTH2", repeated_reification(kg, pool, 2, seed=args.seed), 2),
        ]
        line = []
        for name, rw, passes in settings:
            if rw is None:
                vkg, ev, fl, vft = kg, sel, None, filter_triples
            else:
                vkg, ev, _vf, fl, rm = rewritten_view(kg, rw, sel, filter_triples)
                vft = rw.map_direct_triples(filter_triples, rm)
            res = three_ways(model, vkg, ev, vft, device, args.batch_size, fl, passes)
            for way in ("raw", "canon", "shortcut"):
                pooled.setdefault(f"{name}/{way}", {"ranks": [], "top1": [], "keep": []})
                pooled[f"{name}/{way}"]["ranks"].append(res[way]["ranks"])
                pooled[f"{name}/{way}"]["top1"].append(res[way]["top1"])
                pooled[f"{name}/{way}"]["keep"].append(res[way]["keep"])
            line.append(f"{name}: " + "/".join(
                f"{ranking_metrics(res[w]['ranks'])['mrr']:.3f}" for w in ("raw", "canon", "shortcut")))
        print(f"[fold {fi}] n={len(sel)}  " + "  ".join(line) + f"  ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== pooled: MRR raw / +canon / +shortcut   (EVC vs original in brackets) ===")
    base_r = torch.cat(base_pool["ranks"]); base_t1 = torch.cat(base_pool["top1"])
    summary = {}
    for name in ("UNTOUCHED", "T2_uniform", "MIXED", "DEPTH2"):
        cells, row = [], {}
        for way in ("raw", "canon", "shortcut"):
            p = pooled[f"{name}/{way}"]
            r = torch.cat(p["ranks"]); t1 = torch.cat(p["top1"])
            keep = torch.cat([torch.cat([k, k]) for k in p["keep"]])
            m = ranking_metrics(r)["mrr"]
            e = equivalent_view_consistency(base_t1[keep], t1)
            ci = paired_bootstrap_ci(base_r[keep], r, seed=args.seed)
            row[way] = {"mrr": m, "evc": e, "delta_vs_original": ci["delta_mrr"],
                        "ci": [ci["ci_low"], ci["ci_high"]], "n": int(r.numel())}
            cells.append(f"{m:.4f} [{e:.2f}]")
        if "canon" in row and "shortcut" in row and row["canon"]["n"] == row["shortcut"]["n"]:
            pc, ps = pooled[f"{name}/canon"], pooled[f"{name}/shortcut"]
            ci = paired_bootstrap_ci(torch.cat(pc["ranks"]), torch.cat(ps["ranks"]), seed=args.seed)
            row["shortcut_minus_canon"] = {"delta": ci["delta_mrr"], "ci": [ci["ci_low"], ci["ci_high"]]}
            cells.append(f"shortcut-canon {ci['delta_mrr']:+.4f} [{ci['ci_low']:+.4f},{ci['ci_high']:+.4f}]")
        summary[name] = row
        print(f"  {name:<11} " + "   ".join(cells))

    out = Path(args.out) / f"{args.dataset}_shortcut_kfold{args.folds}_seed{args.seed}.json"
    out.write_text(json.dumps({"dataset": args.dataset, "pooled": summary}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
