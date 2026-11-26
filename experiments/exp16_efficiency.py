"""Experiment 16 -- what every intervention costs in time and graph size.

The plan's rule: never claim robustness while hiding a 10-100x penalty. This
measures, per dataset, the wall-clock of building each view and of the two
normalisers, plus node/edge/relation inflation. CPU only; no model.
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
from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.compose import repeated_reification  # noqa: E402
from schema_shift.rewrites.mixed import MixedSchema  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402


def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CoDExSmall,ConceptNet100k,WN18RR,AristoV4,DBpedia100k,FB15k237,YAGO310,Hetionet")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--purity", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    rows = {}
    print(f"{'dataset':<15} {'|V|':>8} {'|E|':>9} | {'reify s':>7} {'xV':>5} {'xE':>5} | "
          f"{'mixed s':>7} | {'depth2 s':>8} {'xV':>5} | {'canon s':>7} | {'shortcut s':>10}")
    for name in args.datasets.split(","):
        try:
            kg, ev, _ = load_source_kg(name, args.root)
        except Exception as e:
            print(f"{name:<15} skipped ({type(e).__name__})"); continue
        folds = stratified_folds(ev, kg.num_relations, 5, 0)
        pool = [r for r in range(kg.num_relations) if r not in set(folds[0])]
        v1, t_reif = timed(lambda: Reification(seed=0, scope="context", reify_relations=pool).transform(kg))
        _, t_mixed = timed(lambda: MixedSchema(seed=0, rewrite_relations=pool).transform(kg))
        v2, t_d2 = timed(lambda: repeated_reification(kg, pool, 2, seed=0).transform(kg))
        _, t_canon = timed(lambda: structural_canonicalize(v1.kg, purity=args.purity))
        _, t_short = timed(lambda: shortcut_augment(v1.kg))
        r = {"num_nodes": kg.num_nodes, "num_triples": kg.num_triples,
             "reify_seconds": t_reif, "reify_node_inflation": v1.kg.num_nodes / kg.num_nodes,
             "reify_edge_inflation": v1.kg.num_triples / kg.num_triples,
             "mixed_seconds": t_mixed, "depth2_seconds": t_d2,
             "depth2_node_inflation": v2.kg.num_nodes / kg.num_nodes,
             "canon_seconds_on_reified": t_canon, "shortcut_seconds_on_reified": t_short}
        rows[name] = r
        print(f"{name:<15} {kg.num_nodes:>8,} {kg.num_triples:>9,} | {t_reif:>7.2f} "
              f"{r['reify_node_inflation']:>5.1f} {r['reify_edge_inflation']:>5.1f} | {t_mixed:>7.2f} | "
              f"{t_d2:>8.2f} {r['depth2_node_inflation']:>5.1f} | {t_canon:>7.2f} | {t_short:>10.2f}", flush=True)
    out = Path(args.out) / (f"efficiency_purity{args.purity:g}.json" if args.purity > 0 else "efficiency.json")
    out.write_text(json.dumps(rows, indent=2)); print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
