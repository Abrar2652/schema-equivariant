"""Why is ULTRA not invariant to relation inversion?

Inversion carries zero information for a model that already augments the graph
with an inverse edge for every fact -- yet Experiment 1 measures a real drop and
an EVC near zero. This script isolates the mechanism.

Claim under test
----------------
Under global inversion the *augmented* edge multiset is preserved exactly, up to
the relabelling sigma(r) = r + R (mod 2R). ULTRA's relation-interaction graph is
therefore also preserved, but with its four fundamental interaction types
permuted: head-head <-> tail-tail and head-tail <-> tail-head. ``RelNBFNet``
learns four *distinct* embeddings for those types, so relation representations
move even though the input KG is informationally identical.

If that is the whole story, then symmetrising the four embeddings
(emb[hh] = emb[tt], emb[ht] = emb[th]) must restore exact invariance.

Step 1 checks the structural claim on the relation graph alone -- no model.
Step 2 checks the architectural claim by symmetrising and re-measuring.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from experiments.exp01_brittleness import build_model, load_source_kg, pick_query_relations  # noqa: E402
from metrics.consistency import equivalent_view_consistency, prediction_distribution_drift  # noqa: E402
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.adapters.ultra_variants import (  # noqa: E402
    UltraConsistentQueryRelation, UltraTiedInteractions,
)
from schema_shift.rewrites.inverse import RelationInversion  # noqa: E402

TYPE_SWAP = {0: 1, 1: 0, 2: 3, 3: 2}  # hh<->tt, ht<->th


def relation_graph_edge_set(data) -> set[tuple[int, int, int]]:
    rg = data.relation_graph
    return {(int(a), int(b), int(c))
            for a, b, c in zip(rg.edge_index[0], rg.edge_index[1], rg.edge_type)}


def check_relation_graph_symmetry(orig, inv, num_rel_aug: int) -> dict:
    """How is RG(T1(G)) related to RG(G)?

    Global inversion swaps every relation with its ULTRA-added inverse, so view
    relation ``r`` carries the head/tail sets of source relation ``sigma(r) = r+R``.
    Under that relabelling the four interaction types should be *preserved*
    (``Ahh_view(a,b) = Ahh_src(sigma a, sigma b)``), not swapped -- we test both.
    """
    R = num_rel_aug // 2
    sigma = lambda r: (r + R) % num_rel_aug  # noqa: E731
    E_o, E_i = relation_graph_edge_set(orig), relation_graph_edge_set(inv)
    plain = {(sigma(a), sigma(b), c) for a, b, c in E_o}
    swapped = {(sigma(a), sigma(b), TYPE_SWAP[c]) for a, b, c in E_o}
    jac = lambda X, Y: len(X & Y) / max(len(X | Y), 1)  # noqa: E731
    return {
        "num_edges_original": len(E_o),
        "num_edges_inverted": len(E_i),
        "sigma_only_exact_match": plain == E_i,
        "sigma_only_jaccard": jac(plain, E_i),
        "sigma_typeswap_exact_match": swapped == E_i,
        "sigma_typeswap_jaccard": jac(swapped, E_i),
        "identity_jaccard": jac(E_o, E_i),
    }


def build_variant(cls, ckpt: str, device):
    rel = {"class": "RelNBFNet", "input_dim": 64, "hidden_dims": [64] * 6,
           "message_func": "distmult", "aggregate_func": "sum",
           "short_cut": True, "layer_norm": True}
    ent = {"class": "EntityNBFNet", "input_dim": 64, "hidden_dims": [64] * 6,
           "message_func": "distmult", "aggregate_func": "sum",
           "short_cut": True, "layer_norm": True}
    m = cls(rel_model_cfg=rel, entity_model_cfg=ent)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    return m.to(device)


def evaluate(model, kg, eval_src, filter_triples, rewrite, device, bs, n_pdd):
    if rewrite is None:
        view_kg, eval_view = kg, eval_src
        vfilter = FilterIndex(filter_triples)
        flipped = torch.zeros(len(eval_src), dtype=torch.bool)
    else:
        view = rewrite.transform(kg)
        rewrite.bind_manifest(view)
        view_kg = view.kg
        rm = view.manifest.relation_map
        eval_view = rewrite.map_direct_triples(eval_src, rm)
        vfilter = FilterIndex(rewrite.map_direct_triples(filter_triples, rm))
        drm = rewrite.direct_relation_map(rm)
        flipped = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])
    data = kg_to_ultra_data(view_kg, eval_view)
    out = score_view(model, data, eval_view, eval_view, vfilter,
                     view_kg.num_semantic_nodes, device, bs, flipped=flipped)
    sub = score_view(model, data, eval_view[:n_pdd], eval_view[:n_pdd], vfilter,
                     view_kg.num_semantic_nodes, device, bs, keep_scores=True,
                     flipped=flipped[:n_pdd])
    return {
        "metrics": ranking_metrics(torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])),
        "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]),
        "scores": torch.cat([sub["sem_tail_scores"], sub["sem_head_scores"]]),
        "data": data,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_4g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-relations", type=int, default=10)
    ap.add_argument("--max-eval", type=int, default=800)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    Q = pick_query_relations(eval_triples, kg.num_relations, args.query_relations)
    eval_src = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
    if args.max_eval and len(eval_src) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        eval_src = eval_src[torch.randperm(len(eval_src), generator=g)[:args.max_eval]]
    n_pdd = min(512, len(eval_src))
    rw = RelationInversion(seed=args.seed, fraction=1.0)

    report = {"dataset": args.dataset, "num_eval_triples": int(len(eval_src))}

    model = build_model(args.ckpt, device)
    base = evaluate(model, kg, eval_src, filter_triples, None, device, args.batch_size, n_pdd)
    inv = evaluate(model, kg, eval_src, filter_triples, rw, device, args.batch_size, n_pdd)

    # -- Step 1: structural claim, no model involved ------------------------
    report["relation_graph"] = check_relation_graph_symmetry(
        base["data"], inv["data"], int(base["data"].num_relations))
    print("[step 1] relation graph under inversion:")
    for k, v in report["relation_graph"].items():
        print(f"    {k}: {v}")

    # -- Step 2: architectural claim ---------------------------------------
    report["as_shipped"] = {
        "original_mrr": base["metrics"]["mrr"],
        "inverted_mrr": inv["metrics"]["mrr"],
        "rel_drop_pct": 100 * (base["metrics"]["mrr"] - inv["metrics"]["mrr"]) / base["metrics"]["mrr"],
        "evc": equivalent_view_consistency(base["top1"], inv["top1"]),
        "pdd_js": prediction_distribution_drift(base["scores"], inv["scores"]),
    }
    print(f"\n[step 2a] as shipped: MRR {base['metrics']['mrr']:.4f} -> "
          f"{inv['metrics']['mrr']:.4f} ({report['as_shipped']['rel_drop_pct']:+.1f}%), "
          f"EVC {report['as_shipped']['evc']:.3f}, PDD {report['as_shipped']['pdd_js']:.4f}")

    for label, key, ctor in [
        ("relation-encoder seeded at the relation actually read",
         "consistent_query_relation", UltraConsistentQueryRelation),
        ("4 interaction embeddings tied (negative control)",
         "tied_interactions", UltraTiedInteractions),
    ]:
        m = build_variant(ctor, args.ckpt, device)
        if key == "tied_interactions":
            m.tie()
        b2 = evaluate(m, kg, eval_src, filter_triples, None, device, args.batch_size, n_pdd)
        i2 = evaluate(m, kg, eval_src, filter_triples, rw, device, args.batch_size, n_pdd)
        report[key] = {
            "original_mrr": b2["metrics"]["mrr"],
            "inverted_mrr": i2["metrics"]["mrr"],
            "rel_drop_pct": 100 * (b2["metrics"]["mrr"] - i2["metrics"]["mrr"]) / b2["metrics"]["mrr"],
            "evc": equivalent_view_consistency(b2["top1"], i2["top1"]),
            "pdd_js": prediction_distribution_drift(b2["scores"], i2["scores"]),
        }
        r = report[key]
        print(f"[step 2b] {label}:\n    original MRR {r['original_mrr']:.4f} -> "
              f"inverted {r['inverted_mrr']:.4f} ({r['rel_drop_pct']:+.1f}%), "
              f"EVC {r['evc']:.3f}, PDD {r['pdd_js']:.4f}")

    out = Path(args.out) / f"{args.dataset}_inversion_mechanism_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
