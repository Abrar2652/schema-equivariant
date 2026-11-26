"""FLOCK under independent sampling replicates (stochastic-model consistency).

Views per fold: original (2R replicates, split into two independent groups of R),
renamed, reified, deleted, normalized (reified -> normalizer at s=1, tau=0.9; edge-exact
on CoDExSmall per the exact-recovery audit), each with R replicates. Every replicate uses its own sampling seed;
per-query ranks and top-1 predictions are stored for every replicate.

Budget is explicit (--walk-num, --test-samples). FLOCK's published zero-shot settings:
CoDExSmall n16/ensemble16; ConceptNet100k n128/16; AristoV4 n256/4; DBpedia100k and
Hetionet n512/2 (third_party/flock/scripts/entity_zeroshot.sh).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party" / "ultra"))
from baselines.canonicalization_variants import canonicalize_variant  # noqa: E402
from experiments.exp25_exact_recovery_audit import compare  # noqa: E402
from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.adapters.flock_adapter import build_flock, kg_to_flock_data, score_view_flock  # noqa: E402
from schema_shift.adapters.ultra_adapter import FilterIndex  # noqa: E402
from schema_shift.rewrites.ablation import EvidenceDeletion  # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "flock" / "checkpoints" / "flock_entity.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--walk-num", type=int, default=16)
    ap.add_argument("--test-samples", type=int, default=16)
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--views", default="original,renamed,reified,deleted,normalized")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "flock_replicates"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    if args.mem_gb > 0:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2**30 / total), device)
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, 5, args.seed)
    model = build_flock(args.ckpt, device, walk_num=args.walk_num, test_samples=args.test_samples)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_flock_n{args.walk_num}_ens{args.test_samples}_cap{args.cap}_R{args.replicates}_seed{args.seed}"
    store, meta = {}, {"args": vars(args), "folds": {}}
    R = args.replicates
    for fi in [int(x) for x in args.folds.split(",")]:
        Q = folds[fi]
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if args.cap and len(sel) > args.cap:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.cap]]
        store[fi] = {"queries_src": sel.clone(), "views": {}}
        meta["folds"][fi] = {"n_triples": int(len(sel)), "views": {}}
        specs = []
        for v in args.views.split(","):
            if v == "original":
                specs.append(("original", kg, sel, filter_triples, 2 * R, {}))
            elif v in ("renamed", "reified", "deleted", "normalized"):
                rw = {"renamed": RelationPermutation(seed=args.seed),
                      "deleted": EvidenceDeletion(seed=args.seed, delete_relations=pool)}.get(
                    v, Reification(seed=args.seed, scope="context", reify_relations=pool))
                view = rw.transform(kg)
                if hasattr(rw, "bind_manifest"):
                    rw.bind_manifest(view)
                rm = view.manifest.relation_map
                vkg, ev, vft = view.kg, rw.map_direct_triples(sel, rm), rw.map_direct_triples(filter_triples, rm)
                drm = rw.direct_relation_map(rm)
                assert not any(drm[int(r)][1] for r in sel[:, 1])
                info = {}
                if v == "normalized":
                    ckg, rep = canonicalize_variant(vkg, 1, 0.9, variant="A")
                    remap = rep["kept_relation_map"]
                    cmp_ = compare(kg, ckg, {r: remap.get(q, -1) for r, q in rm.direct.items()})
                    info = {"exact_recovery": cmp_["exact_recovery"], "residual_mediators": cmp_["residual_mediators"],
                            "missing_edges": cmp_["missing_edges"], "spurious_edges": cmp_["spurious_edges"]}
                    ev = ev.clone(); ev[:, 1] = torch.tensor([remap[int(r)] for r in ev[:, 1]])
                    fk = torch.tensor([int(r) in remap for r in vft[:, 1]])
                    vft = vft[fk].clone(); vft[:, 1] = torch.tensor([remap[int(r)] for r in vft[:, 1]])
                    vkg = ckg
                specs.append((v, vkg, ev, vft, R, info))
        for name, vkg, ev, vft, reps, info in specs:
            data = kg_to_flock_data(vkg, ev, device=device)
            fidx = FilterIndex(vft)
            ranks, top1, secs = [], [], []
            for k in range(reps):
                t0 = time.time()
                # distinct, non-overlapping sampling seeds per (fold, view, replicate)
                sd = 100000 * (fi + 1) + 1000 * ({"original": 1, "renamed": 2, "reified": 3, "deleted": 4, "normalized": 5}[name]) + k + args.seed
                o = score_view_flock(model, data, ev, ev, fidx, vkg.num_semantic_nodes, device,
                                     args.batch_size, seed=sd)
                ranks.append(torch.cat([o["sem_tail_rank"], o["sem_head_rank"]]))
                top1.append(torch.cat([o["sem_tail_top1"], o["sem_head_top1"]]))
                secs.append(round(time.time() - t0, 1))
                print(f"  [f{fi}] {name} rep {k}: MRR {float((1/ranks[-1].float()).mean()):.4f} ({secs[-1]}s)", flush=True)
            store[fi]["views"][name] = {"ranks": torch.stack(ranks), "top1": torch.stack(top1)}
            meta["folds"][fi]["views"][name] = {"replicates": reps, "seconds": secs, "nodes": vkg.num_nodes, **info}
            torch.save(store, out_dir / f"{stem}.pt")
            (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    print("done", stem, flush=True)


if __name__ == "__main__":
    main()
