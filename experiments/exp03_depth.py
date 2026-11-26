"""Experiment 3 -- rewrite depth vs. schema robustness.

Repeated context reification: stage 1 rewrites a relation subset, each later
stage rewrites the role relations the previous stage produced. Query relations
are never rewritten, so at **every depth** the evaluation query is the same
1-hop link prediction over the same semantic candidate universe with the same
filtered set. The only thing that changes is that one original edge now spans
``2**d`` graph hops.

That makes depth a direct test of the receptive-field account: an L-layer
conditional message-passing KGFM reaches L hops, so it should hold up while
``2**d <= L`` and fall off once the semantic neighbourhood it needs no longer
fits. With ULTRA's 6 layers the predicted knee is between d=2 (4 hops) and
d=3 (8 hops).

The same script also runs the depth-matched control: the identical views scored
by a model whose layer count is doubled by unrolling the trained layers, which
separates "the encoding confused it" from "the encoding outran its budget".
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

from experiments.exp01_brittleness import (  # noqa: E402
    build_model, load_source_kg, nested_subset_from, pick_query_relations,
)
from metrics.consistency import (  # noqa: E402
    equivalent_view_consistency, paired_bootstrap_ci, prediction_distribution_drift,
)
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.compose import repeated_reification  # noqa: E402
from schema_shift.rewrites.ablation import EvidenceDeletion, MatchedStructureNoise  # noqa: E402
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402


def unroll_layers(model, factor: int):
    """Repeat the trained entity-model layers ``factor`` times.

    A crude but honest depth-matched control: it doubles the receptive field
    without inventing new parameters. It is *not* a proposed method -- an
    untrained unrolling will cost accuracy on the original view too, which is
    exactly why the control is reported for every view including the original.
    """
    import copy
    from torch import nn
    layers = list(model.entity_model.layers)
    model.entity_model.layers = nn.ModuleList(
        [copy.deepcopy(l) for _ in range(factor) for l in layers])
    return model


def run_view(model, kg, eval_src, filter_triples, rewrite, device, bs, n_pdd):
    if rewrite is None:
        view_kg, eval_view = kg, eval_src
        vfilter = FilterIndex(filter_triples)
        flipped = torch.zeros(len(eval_src), dtype=torch.bool)
        stats = {"validator": "identity"}
    else:
        view = rewrite.transform(kg)
        view_kg, rm = view.kg, view.manifest.relation_map
        atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                 for d in ("tail", "head")]
        skip_validation = isinstance(rewrite, (EvidenceDeletion, MatchedStructureNoise))
        rep = ({"status": "pass", "num_atoms": 0} if skip_validation else
               check_answer_preservation(Index(kg), Index(view_kg), atoms,
                                         lambda a: rewrite.translate_query(a, rm)))
        if rep["status"] != "pass":
            return None, {"validator": "fail", "num_violated": rep["num_violated"],
                          "failures": rep["failures"][:3]}
        eval_view = rewrite.map_direct_triples(eval_src, rm)
        vfilter = FilterIndex(rewrite.map_direct_triples(filter_triples, rm))
        drm = rewrite.direct_relation_map(rm)
        flipped = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])
        stats = {"validator": "not-applicable (floor control)" if skip_validation
                 else "pass", "validated_atoms": rep["num_atoms"]}

    data = kg_to_ultra_data(view_kg, eval_view)
    out = score_view(model, data, eval_view, eval_view, vfilter,
                     view_kg.num_semantic_nodes, device, bs, flipped=flipped)
    sub = score_view(model, data, eval_view[:n_pdd], eval_view[:n_pdd], vfilter,
                     view_kg.num_semantic_nodes, device, bs, keep_scores=True,
                     flipped=flipped[:n_pdd])
    res = {
        "ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
        "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]),
        "scores": torch.cat([sub["sem_tail_scores"], sub["sem_head_scores"]]),
    }
    stats.update({"num_nodes": view_kg.num_nodes, "num_triples": view_kg.num_triples,
                  "num_relations": view_kg.num_relations})
    return res, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--query-relations", type=int, default=10)
    ap.add_argument("--max-eval", type=int, default=1000)
    ap.add_argument("--unroll", type=int, default=0,
                    help="also score every view with layers unrolled x this factor")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    Q = pick_query_relations(eval_triples, kg.num_relations, args.query_relations)
    pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    S = nested_subset_from(pool, args.fraction, args.seed)
    eval_src = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
    if args.max_eval and len(eval_src) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        eval_src = eval_src[torch.randperm(len(eval_src), generator=g)[:args.max_eval]]
    n_pdd = min(512, len(eval_src))
    print(f"[source] {kg.stats()}")
    print(f"[eval] {len(eval_src)} triples, {len(Q)} query relations, "
          f"{len(S)}/{len(pool)} pool relations rewritten per stage", flush=True)

    models = [("ultra_L6", build_model(args.ckpt, device))]
    if args.unroll > 1:
        models.append((f"ultra_L{6 * args.unroll}_unrolled",
                       unroll_layers(build_model(args.ckpt, device), args.unroll)))

    records = []
    for mname, model in models:
        base = None
        floor_mrr = None
        noise_mrr = None
        # depth -1 is the floor control: the same relations DELETED, not re-encoded
        for depth in [0, -1, -2] + list(range(1, args.max_depth + 1)):
            t0 = time.time()
            if depth == 0:
                rw = None
            elif depth == -1:
                rw = EvidenceDeletion(seed=args.seed, delete_relations=S)
            elif depth == -2:
                rw = MatchedStructureNoise(seed=args.seed, delete_relations=S)
            else:
                rw = repeated_reification(kg, S, depth, seed=args.seed)
            res, stats = run_view(model, kg, eval_src, filter_triples, rw,
                                  device, args.batch_size, n_pdd)
            if res is None:
                print(f"[{mname} d={depth}] VALIDATOR FAIL", stats, flush=True)
                records.append({"model": mname, "depth": depth, **stats})
                continue
            m = ranking_metrics(res["ranks"])
            m.update({"model": mname, "depth": depth,
                      "semantic_hops_per_edge": (2 ** depth) if depth > 0 else
                                                (1 if depth == 0 else None),
                      "seconds": round(time.time() - t0, 1), **stats})
            if base is None:
                base = res
                base_mrr = m["mrr"]
            else:
                m["evc"] = equivalent_view_consistency(base["top1"], res["top1"])
                m["pdd_js"] = prediction_distribution_drift(base["scores"], res["scores"])
                m["rel_drop_pct"] = 100 * (1 - m["mrr"] / base_mrr)
                m.update(paired_bootstrap_ci(base["ranks"], res["ranks"], seed=args.seed))
                if depth == -1:
                    floor_mrr = m["mrr"]
                elif depth == -2:
                    noise_mrr = m["mrr"]
                if depth > 0 and floor_mrr is not None and base_mrr > floor_mrr:
                    # Schema Cost Ratio: schema cost of the re-encoding, in units of
                    # what the facts are worth under the canonical encoding.
                    # SCR > 1 means the model would score higher if the facts had
                    # simply been deleted than it does with them re-encoded losslessly.
                    m["schema_cost_ratio"] = (base_mrr - m["mrr"]) / (base_mrr - floor_mrr)
                if depth > 0 and noise_mrr is not None and floor_mrr is not None \
                        and floor_mrr > noise_mrr:
                    # how far the model climbs from same-shaped random structure
                    # back towards a clean graph: 1.0 = reads the re-encoding perfectly
                    m["structure_recovery"] = (m["mrr"] - noise_mrr) / (floor_mrr - noise_mrr)
            records.append(m)
            label = {-1: "DELETED", -2: "NOISE"}.get(depth, f"d={depth}")
            hops = "-" if depth < 0 else str(2 ** depth if depth else 1)
            scr, rec = m.get("schema_cost_ratio"), m.get("structure_recovery")
            print(f"[{mname} {label:>8}] hops/edge {hops:>2}  MRR {m['mrr']:.4f}  "
                  f"H@10 {m['hits@10']:.4f}  EVC {m.get('evc', float('nan')):.3f}  "
                  f"drop {m.get('rel_drop_pct', 0):+.1f}%"
                  + (f"  SCR {scr:.2f}" if scr is not None else "")
                  + (f"  rec {rec:.2f}" if rec is not None else "")
                  + f"  |V| {m['num_nodes']}  ({m['seconds']}s)", flush=True)

    out = Path(args.out) / f"{args.dataset}_depth_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "query_relations": Q,
                               "stage_relations": S, "fraction": args.fraction,
                               "num_eval_triples": int(len(eval_src)),
                               "records": records}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
