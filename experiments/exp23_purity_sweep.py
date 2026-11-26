"""Is the purity threshold a knife edge? Sweep it and measure both error types.

Structural only -- no model, no GPU. For each threshold we count how many *genuine*
nodes the normaliser destroys on the untouched graph (false positives) and how many
of the rewrite's own mediators it recovers on a reified view (true positives). A wide
flat region containing the value we use is the answer to "you tuned it".
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp01_brittleness import load_source_kg          # noqa: E402
from experiments.exp05_kfold import stratified_folds              # noqa: E402
from baselines.canonicalization import structural_canonicalize    # noqa: E402
from schema_shift.rewrites.reification import Reification         # noqa: E402
import torch                                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CoDExSmall,WN18RR,DBpedia100k,AristoV4")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--thresholds", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.99,1.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    taus = [float(x) for x in args.thresholds.split(",")]
    rows = {}
    for ds in args.datasets.split(","):
        kg, ev, ft = load_source_kg(ds, args.root)
        folds = stratified_folds(ev, kg.num_relations, 5, args.seed)
        pool = [r for r in range(kg.num_relations) if r not in set(folds[args.fold])]
        view = Reification(seed=args.seed, scope="context", reify_relations=pool).transform(kg)
        vkg = view.kg
        fresh_total = vkg.num_nodes - vkg.num_semantic_nodes
        rows[ds] = []
        for t in taus:
            _, ru = structural_canonicalize(kg, min_support=args.min_support, purity=t)
            _, rv = structural_canonicalize(vkg, min_support=args.min_support, purity=t)
            genuine_on_view = rv["collapsed_nodes"] - (rv["nodes_before"] - rv["nodes_after"])
            rows[ds].append({"tau": t,
                             "false_positives_untouched": ru["collapsed_nodes"],
                             "fp_frac_untouched": ru["collapsed_nodes"] / max(kg.num_nodes, 1),
                             "mediators_recovered": rv["nodes_before"] - rv["nodes_after"],
                             "mediators_total": fresh_total,
                             "recall": (rv["nodes_before"] - rv["nodes_after"]) / max(fresh_total, 1),
                             "genuine_collapsed_on_view": genuine_on_view})
            print(f"  {ds:<14} tau={t:<5} FP(untouched)={ru['collapsed_nodes']:>6}  "
                  f"recall={(rv['nodes_before']-rv['nodes_after'])/max(fresh_total,1):.4f}  "
                  f"genuine-on-view={genuine_on_view:>6}", flush=True)
    p = Path(args.out) / "purity_sweep.json"
    p.write_text(json.dumps({"min_support": args.min_support, "fold": args.fold, "rows": rows}, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
