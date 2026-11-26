"""After the purity-filtered, path-aware normalizer undoes the real Freebase CVT
expansion, is the resulting graph *equal* to the collapsed original as a set of triples, up to the
relabeling of recovered relations? Pure CPU check; records counts and a relation-wise bijection test."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.rewrites.freebase_cvt import FreebaseCVTExpansion, load_relation_names  # noqa: E402
from baselines.canonicalization import structural_canonicalize  # noqa: E402

def pair_sets(triples):
    d = defaultdict(set)
    for h, r, t in triples.tolist(): d[r].add((h, t))
    return d

def compare(orig, norm):
    A, B = pair_sets(orig.triples), pair_sets(norm.triples)
    # bijection: every normalized relation's pair set must equal exactly one original relation's pair set
    inv = defaultdict(list)
    for r, s in A.items(): inv[frozenset(s)].append(r)
    matched, unmatched = {}, []
    used = set()
    for r2, s in B.items():
        cands = [r for r in inv.get(frozenset(s), []) if r not in used]
        if cands: matched[r2] = cands[0]; used.add(cands[0])
        else: unmatched.append(r2)
    missing = [r for r in A if r not in used]
    return {"orig_nodes": orig.num_nodes, "norm_nodes": norm.num_nodes,
            "orig_triples": orig.num_triples, "norm_triples": norm.num_triples,
            "orig_relations": len(A), "norm_relations": len(B),
            "relations_matched_by_identical_pair_set": len(matched),
            "normalized_relations_unmatched": len(unmatched), "original_relations_unrecovered": len(missing),
            "triple_multiset_equal_up_to_relabeling": (len(unmatched) == 0 and len(missing) == 0
                                                       and orig.num_triples == norm.num_triples)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--raw", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"
                                         / "fb15k237" / "FB15k-237" / "raw"))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--purity", type=float, default=0.9)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics" / "freebase_cvt_normalization_equality.json"))
    a = ap.parse_args()
    kg, ev, _ = load_source_kg("FB15k237", a.root); names = load_relation_names(a.raw)
    probe = FreebaseCVTExpansion(names, seed=a.seed); expandable = set(probe.expandable())
    folds = stratified_folds(ev, kg.num_relations, a.folds, a.seed)
    out = {"dataset": "FB15k237", "expandable_relations": len(expandable), "per_fold": {}}
    for fi, Q in enumerate(folds):
        pool = sorted(expandable - set(Q))
        view = FreebaseCVTExpansion(names, seed=a.seed, expand_relations=pool).transform(kg)
        vkg = view.kg
        for motifs in (("reification", "path"), ("reification",)):
            norm, rep = structural_canonicalize(vkg, purity=a.purity, motifs=motifs)
            key = "+".join(motifs)
            r = compare(kg, norm); r["view_nodes"] = vkg.num_nodes; r["view_triples"] = vkg.num_triples
            r["normalizer_report"] = {k: v for k, v in rep.items() if isinstance(v, (int, float))}
            out["per_fold"].setdefault(str(fi), {})[key] = r
            print(f"[fold {fi}] motifs={key}: view {vkg.num_nodes} nodes/{vkg.num_triples} triples -> "
                  f"{norm.num_nodes}/{norm.num_triples}; equal up to relabeling: {r['triple_multiset_equal_up_to_relabeling']} "
                  f"(matched {r['relations_matched_by_identical_pair_set']}, unmatched {r['normalized_relations_unmatched']}, unrecovered {r['original_relations_unrecovered']})", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=2)); print("wrote", a.out)
