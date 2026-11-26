"""An independent check of the relation-purity confinement condition.

Re-implements, from raw triples only and without calling the normalizer, the candidate keys
(reification: in-degree 0 / out-degree 2; path: in 1 / out 1), the support threshold and the
family-scoped purity test, and reports every key that would be accepted. On an untouched graph
the expected answer is "none". On a rewritten view it also reports whether any accepted key has a
candidate that is a genuine (non-fresh) node.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from experiments.exp01_brittleness import load_source_kg  # noqa: E402

def accepted_keys(triples, num_nodes, min_support=2, purity=0.9):
    ins, outs = defaultdict(list), defaultdict(list)
    rel_total = defaultdict(int)
    for h, r, t in triples.tolist():
        outs[h].append((r, t)); ins[t].append((r, h)); rel_total[r] += 1
    cand = {}
    for n in range(num_nodes):
        i, o = ins.get(n, []), outs.get(n, [])
        if not i and len(o) == 2:
            cand[n] = ("R",) + tuple(sorted(r for r, _ in o))
        elif len(i) == 1 and len(o) == 1:
            cand[n] = ("P", i[0][0], o[0][0])
    support = defaultdict(int)
    for k in cand.values(): support[k] += 1
    acc = {k for k, c in support.items() if c >= min_support}
    on = defaultdict(int)
    for n, k in cand.items():
        if k not in acc: continue
        fam = k[0]
        if fam == "R":
            for r, _ in outs[n]: on[(fam, r)] += 1
        else:
            for r, _ in ins[n]: on[(fam, r)] += 1
            for r, _ in outs[n]: on[(fam, r)] += 1
    final = {k for k in acc if all(on[(k[0], r)] >= purity * rel_total[r] for r in k[1:])}
    return cand, support, final

def report(kg, num_semantic, min_support=2, purity=0.9):
    cand, support, final = accepted_keys(kg.triples, kg.num_nodes, min_support, purity)
    genuine_hits = {k: sum(1 for n, kk in cand.items() if kk == k and n < num_semantic) for k in final}
    return {"num_nodes": kg.num_nodes, "num_triples": kg.num_triples, "candidates": len(cand),
            "keys_with_support": sum(1 for c in support.values() if c >= min_support),
            "keys_accepted_support_and_purity": len(final),
            "accepted_keys_touching_genuine_nodes": sum(1 for v in genuine_hits.values() if v > 0),
            "genuine_nodes_under_accepted_keys": sum(genuine_hits.values()),
            "nodes_under_accepted_keys": sum(1 for n, k in cand.items() if k in final)}

def composition_mode(a):
    """On the tested composition views, does any accepted key touch a genuine node?"""
    from experiments.exp05_kfold import stratified_folds
    from schema_shift.compose import repeated_reification
    from schema_shift.rewrites.reification import Reification
    out = {}
    for name in a.datasets.split(","):
        kg, ev, _ = load_source_kg(name, a.root)
        folds = stratified_folds(ev, kg.num_relations, 5, a.seed)
        for fi in [int(x) for x in a.folds.split(",")]:
            Q = folds[fi]; pool = [r for r in range(kg.num_relations) if r not in set(Q)]
            views = {"depth1": Reification(seed=a.seed, scope="context", reify_relations=pool)}
            for d in (2, 3):
                if d <= a.max_depth: views[f"depth{d}"] = repeated_reification(kg, pool, d, seed=a.seed)
            for vname, rw in views.items():
                vkg = rw.transform(kg).kg
                r = report(vkg, kg.num_semantic_nodes, a.min_support, a.purity)
                out.setdefault(name, {}).setdefault(str(fi), {})[vname] = r
                print(name, "fold", fi, vname, {k: r[k] for k in ("candidates", "keys_accepted_support_and_purity",
                      "accepted_keys_touching_genuine_nodes", "genuine_nodes_under_accepted_keys", "nodes_under_accepted_keys")}, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=2)); print("wrote", a.out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CoDExSmall,ConceptNet100k,DBpedia100k,AristoV4,Hetionet,YAGO310,WN18RR,FB15k237")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--purity", type=float, default=0.9); ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics" / "confinement_check_untouched.json"))
    ap.add_argument("--composition", action="store_true"); ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--max-depth", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); out = {}
    if a.composition:
        composition_mode(a); sys.exit(0)
    for name in a.datasets.split(","):
        kg, _, _ = load_source_kg(name, a.root)
        out[name] = report(kg, kg.num_semantic_nodes, a.min_support, a.purity)
        print(name, out[name], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=2)); print("wrote", a.out)
