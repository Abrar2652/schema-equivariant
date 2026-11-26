"""Experiment 18 -- Prop. 2 as a trained architectural fix, not an inference hack.

Seeding ULTRA's relation encoder at the relation it actually reads restores exact
inversion invariance at inference (EVC 0.999-1.000 on four datasets), but the
released checkpoint was never trained that way and the original-view cost varies
from +5% (DBpedia100k) to -36% (Hetionet). The fair test: fine-tune the SAME
number of steps under both conditionings, on the original view only, and compare

    original-view MRR   (does the fix cost anything once trained for?)
    inversion EVC/MRR   (is invariance still exact after training?)
    reification MRR     (does it change the schema story at all? -- it should not,
                         Prop. 2 is about T1 only)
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

from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp02_inversion_mechanism import build_variant  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from experiments.exp08_view_training import build_view, finetune  # noqa: E402
from metrics.consistency import equivalent_view_consistency, paired_bootstrap_ci  # noqa: E402
from schema_shift.adapters.ultra_adapter import kg_to_ultra_data, ranking_metrics, score_view  # noqa: E402
from schema_shift.adapters.ultra_variants import UltraConsistentQueryRelation  # noqa: E402
from schema_shift.rewrites.inverse import RelationInversion  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from ultra.models import Ultra  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--max-eval", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}"); torch.manual_seed(args.seed)
    kg, ev, ft = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(ev, kg.num_relations, 5, args.seed)
    Q = folds[args.fold]; pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    train_src = kg.triples[torch.isin(kg.triples[:, 1], torch.tensor(Q))]
    sel = ev[torch.isin(ev[:, 1], torch.tensor(Q))]
    if args.max_eval and len(sel) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval]]
    ns = kg.num_semantic_nodes
    views = {"original": None,
             "inverted": RelationInversion(seed=args.seed, fraction=1.0),
             "reified": Reification(seed=args.seed, scope="context", reify_relations=pool)}
    built = {}
    for k, rw in views.items():
        if rw is not None and hasattr(rw, "bind_manifest"):
            pass
        built[k] = build_view(kg, rw, train_src, sel, ft)
    print(f"[fold {args.fold}] {len(Q)} query relations, {len(train_src)} train targets, {len(sel)} eval", flush=True)

    results = {}
    for label, cls in [("shipped_conditioning", Ultra), ("consistent_conditioning", UltraConsistentQueryRelation)]:
        t0 = time.time()
        m = build_variant(cls, args.ckpt, device)
        vkg, vtrain, _, _, _ = built["original"]
        m, bce = finetune(m, kg_to_ultra_data(vkg, vtrain), vtrain, device, args.steps,
                          args.batch_size, args.lr, log_every=0)
        row = {"final_bce": bce}
        base_t1 = None
        for k, (vkg, vtrain, vev, vf, fl) in built.items():
            out = score_view(m, kg_to_ultra_data(vkg, vev), vev, vev, vf, ns, device,
                             args.eval_batch_size, flipped=fl)
            r = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
            t1 = torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])
            row[k] = {**ranking_metrics(r), "_ranks": r}
            if base_t1 is None:
                base_t1 = t1
            else:
                row[k]["evc"] = equivalent_view_consistency(base_t1, t1)
        row["seconds"] = round(time.time() - t0, 1)
        results[label] = row
        print(f"  [{label}] original {row['original']['mrr']:.4f}  inverted {row['inverted']['mrr']:.4f} "
              f"(EVC {row['inverted']['evc']:.3f})  reified {row['reified']['mrr']:.4f} "
              f"(EVC {row['reified']['evc']:.3f})  ({row['seconds']}s)", flush=True)

    a, b = results["shipped_conditioning"], results["consistent_conditioning"]
    ci = paired_bootstrap_ci(a["original"]["_ranks"], b["original"]["_ranks"], seed=args.seed)
    print(f"\n  original-view cost of the fix after matched fine-tuning: {ci['delta_mrr']:+.4f} "
          f"[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]")
    out = Path(args.out) / f"{args.dataset}_prop2_finetune_fold{args.fold}_seed{args.seed}.json"
    out.write_text(json.dumps({k: {kk: ({x: y for x, y in vv.items() if x != "_ranks"} if isinstance(vv, dict) else vv)
                                   for kk, vv in v.items()} for k, v in results.items()}
                              | {"original_delta_ci": ci}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
