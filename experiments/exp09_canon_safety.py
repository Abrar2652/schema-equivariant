"""Experiment 9 -- how safe is canonicalization on graphs nobody rewrote?

Experiment 7 shows a ~100-line structural canonicalizer inverts a *uniform*
synthetic reification essentially exactly, so on that setting a learned method is
not justified. The interesting question is therefore not "can it win" but "where
does it stop being safe".

A canonicalizer recognises a mediator by structure: a node with no incoming base
edges, exactly two outgoing ones, under a relation pair used the same way
elsewhere. Nothing about that signature is specific to a rewrite artefact. Real
knowledge graphs are full of genuine entities with exactly that shape --
Freebase CVT nodes, Wikidata statement nodes, biomedical event entities -- and
collapsing one destroys a real fact and merges two real entities.

This script measures, on the **untouched** graphs, what fraction of nodes and
edges a canonicalizer would fire on if it were deployed. That number is the
false-positive rate it pays for the recovery Experiment 7 credits it with, and it
is measured before any rewrite is applied, so it cannot be an artefact of ours.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from baselines.canonicalization import structural_canonicalize  # noqa: E402
from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from schema_shift.core.kg import KG  # noqa: E402


def mediator_signature_stats(kg: KG, min_support: int = 2) -> dict:
    """Count nodes in an *unrewritten* graph that match the mediator signature."""
    out_edges = defaultdict(list)
    in_count = defaultdict(int)
    for h, r, t in kg.triples.tolist():
        out_edges[h].append((r, t))
        in_count[t] += 1

    pair_support = defaultdict(int)
    cands = {}
    for node, outs in out_edges.items():
        if in_count.get(node, 0) or len(outs) != 2:
            continue
        (r0, t0), (r1, t1) = sorted(outs)
        if r0 == r1:
            continue
        pair_support[(r0, r1)] += 1
        cands[node] = (r0, r1)
    accepted = {p for p, c in pair_support.items() if c >= min_support}
    fired = [n for n, p in cands.items() if p in accepted]
    return {
        "num_nodes": kg.num_nodes,
        "num_triples": kg.num_triples,
        "signature_candidates": len(cands),
        "would_collapse_nodes": len(fired),
        "would_collapse_frac_nodes": len(fired) / max(kg.num_nodes, 1),
        "would_destroy_edges": 2 * len(fired),
        "would_destroy_frac_edges": 2 * len(fired) / max(kg.num_triples, 1),
        "distinct_accepted_pairs": len(accepted),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CoDExSmall,ConceptNet100k,DBpedia100k,"
                                          "AristoV4,Hetionet,YAGO310,NELL995,WN18RR,FB15k237")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--purity", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    rows = {}
    print(f"{'dataset':<16} {'|V|':>9} {'|E|':>10} {'cands':>8} {'fires':>8} "
          f"{'%nodes':>8} {'%edges':>8}")
    for name in args.datasets.split(","):
        try:
            kg, _, _ = load_source_kg(name, args.root)
        except Exception as e:  # dataset unavailable / download failure
            print(f"{name:<16} skipped: {type(e).__name__}: {str(e)[:60]}")
            continue
        s = mediator_signature_stats(kg, args.min_support)   # reification motif only (in 0 / out 2)
        # the library normaliser also knows the PATH motif (in 1 / out 1) -- the real Freebase
        # CVT shape -- which fires far more often on ordinary chains; count both
        _, rep_both = structural_canonicalize(kg, min_support=args.min_support)
        s["would_collapse_nodes_both_motifs"] = rep_both["collapsed_nodes"]
        s["would_collapse_frac_nodes_both_motifs"] = rep_both["collapsed_nodes"] / max(kg.num_nodes, 1)
        s["would_destroy_frac_edges_both_motifs"] = 2 * rep_both["collapsed_nodes"] / max(kg.num_triples, 1)
        s["path_motif_only_nodes"] = rep_both["collapsed_nodes"] - s["would_collapse_nodes"]
        if args.purity > 0:
            _, rep_p = structural_canonicalize(kg, min_support=args.min_support, purity=args.purity)
            s["would_collapse_nodes_purity"] = rep_p["collapsed_nodes"]
            s["purity"] = args.purity
        rows[name] = s
        print(f"{name:<16} {s['num_nodes']:>9,} {s['num_triples']:>10,} "
              f"{s['signature_candidates']:>8,} {s['would_collapse_nodes']:>8,} "
              f"{100*s['would_collapse_frac_nodes']:>7.2f}% "
              f"{100*s['would_destroy_frac_edges']:>7.2f}%   | +path motif: "
              f"{s['would_collapse_nodes_both_motifs']:>8,} nodes "
              f"{100*s['would_collapse_frac_nodes_both_motifs']:>6.2f}% "
              f"{100*s['would_destroy_frac_edges_both_motifs']:>6.2f}% edges", flush=True)

        rows[name]["canon_on_untouched"] = {"collapsed_nodes": rep_both["collapsed_nodes"],
                                            "recovered_edges": rep_both["recovered_edges"]}

    ptag = f"_purity{args.purity:g}" if args.purity > 0 else ""
    out = Path(args.out) / f"canon_safety{ptag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
