"""Dump ULTRA's final query-conditioned candidate states per view, for projection.

Experiment 17 reports that a linear probe recovers *which schema* a graph was written
in at ceiling accuracy against a renaming null. That number is abstract; this saves the
states themselves so the separation can be shown in two dimensions -- a picture of a
representation that has kept the nuisance variable it was supposed to ignore.
"""
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp01_brittleness import build_model, load_source_kg   # noqa: E402
from experiments.exp05_kfold import stratified_folds                    # noqa: E402
from experiments.exp17_schema_probe import latent_states                # noqa: E402
from schema_shift.adapters.ultra_adapter import kg_to_ultra_data        # noqa: E402
from schema_shift.rewrites.reification import Reification               # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation       # noqa: E402
from schema_shift.rewrites.inverse import RelationInversion             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--max-eval", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    kg, ev, ft = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(ev, kg.num_relations, 5, args.seed)
    Q = folds[args.fold]; pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    sel = ev[torch.isin(ev[:, 1], torch.tensor(Q))][: args.max_eval]
    model = build_model(args.ckpt, device).eval()
    ns = kg.num_semantic_nodes
    views = {"original": None,
             "C0_renamed": RelationPermutation(seed=args.seed),
             "C1_inverted": RelationInversion(),
             "T2_reified": Reification(seed=args.seed, scope="context", reify_relations=pool)}
    Z = {}
    for name, rw in views.items():
        if rw is None:
            vkg, tv = kg, sel
        else:
            view = rw.transform(kg)
            if hasattr(rw, "bind_manifest"):
                rw.bind_manifest(view)
            rm = view.manifest.relation_map
            vkg, tv = view.kg, rw.map_direct_triples(sel, rm)
        data = kg_to_ultra_data(vkg, tv).to(device)
        z, p = latent_states(model, data, tv, device, ns, seed=args.seed)
        Z[name] = z
        print(f"  [{name:<12}] states {tuple(z.shape)}", flush=True)
        torch.cuda.empty_cache()
    torch.save({k: v for k, v in Z.items()},
               Path(args.out) / f"{args.dataset}_representations_fold{args.fold}_seed{args.seed}.pt")
    print("wrote representations")


if __name__ == "__main__":
    main()
