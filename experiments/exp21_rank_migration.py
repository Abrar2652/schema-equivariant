"""Per-query paired ranks under each view, so the *shape* of the failure is visible.

Pooled EVC says how often the top-1 answer changed; it cannot say whether the model
degrades gracefully or answers a different question. This dumps the rank of the gold
answer for every evaluated query under the original view and under each rewrite, paired
by query, so a rank-migration plot can show re-encoding scattering further than deletion.
"""
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp01_brittleness import build_model, load_source_kg          # noqa: E402
from experiments.exp05_kfold import stratified_folds                          # noqa: E402
from schema_shift.adapters.ultra_adapter import (                             # noqa: E402
    FilterIndex, kg_to_ultra_data, score_view)
from schema_shift.rewrites.reification import Reification                     # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation             # noqa: E402
from schema_shift.rewrites.ablation import EvidenceDeletion, MatchedStructureNoise  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--all-folds", action="store_true", help="pool every fold, as the diagnosis table does")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    kg, ev, ft = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(ev, kg.num_relations, args.folds, args.seed)
    model = build_model(args.ckpt, device)
    ns = kg.num_semantic_nodes
    fold_ids = range(args.folds) if args.all_folds else [args.fold]
    pooled = {}
    for fi in fold_ids:
      Q = folds[fi]; pool = [r for r in range(kg.num_relations) if r not in set(Q)]
      sel = ev[torch.isin(ev[:, 1], torch.tensor(Q))][: args.max_eval]
      print(f"[{args.dataset} fold {fi}] {len(Q)} query relations, {len(pool)} rewritten, {len(sel)} queries", flush=True)
      views = {"original": None,
               "C0_renaming": RelationPermutation(seed=args.seed),
               "T2_reified": Reification(seed=args.seed, scope="context", reify_relations=pool),
               "FLOOR_deleted": EvidenceDeletion(delete_relations=pool),
               "FLOOR_noise": MatchedStructureNoise(seed=args.seed + 7, delete_relations=pool)}
      out = {}
      for name, rw in views.items():
        if rw is None:
            vkg, tv, vft = kg, sel, ft
        else:
            view = rw.transform(kg)
            if hasattr(rw, "bind_manifest"):
                rw.bind_manifest(view)
            rm = view.manifest.relation_map
            vkg, tv = view.kg, rw.map_direct_triples(sel, rm)
            vft = rw.map_direct_triples(ft, rm)
        res = score_view(model, kg_to_ultra_data(vkg, tv), tv, tv, FilterIndex(vft), ns, device, args.batch_size)
        # both directions, exactly as the diagnosis table pools them, so the figure's
        # MRR is the same quantity as Table 1's rather than a tail-only variant
        rank = torch.cat([res["sem_tail_rank"], res["sem_head_rank"]])
        top1 = torch.cat([res["sem_tail_top1"], res["sem_head_top1"]])
        out[name] = {"rank": rank.tolist(), "top1": top1.tolist()}
        r = rank.float()
        print(f"  [{name:<13}] MRR {float((1/r).mean()):.4f}  median rank {int(r.median())}", flush=True)
        torch.cuda.empty_cache()
      for k, v in out.items():
          pooled.setdefault(k, {"rank": [], "top1": []})
          pooled[k]["rank"] += v["rank"]; pooled[k]["top1"] += v["top1"]
    tag = "allfolds" if args.all_folds else f"fold{args.fold}"
    p = Path(args.out) / f"{args.dataset}_rankmigration_{tag}_seed{args.seed}.json"
    p.write_text(json.dumps({"dataset": args.dataset, "folds": list(fold_ids),
                             "n": len(pooled["original"]["rank"]), "num_semantic": ns, "views": pooled}))
    print("wrote", p)


if __name__ == "__main__":
    main()
