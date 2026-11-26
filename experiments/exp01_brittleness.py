"""Experiment 1 -- do current KGFMs break under answer-preserving schema rewrites?

Design. The primary diagnostic is a **context-only**
rewrite with a **fixed query-relation set**:

  * pick the K most frequent test relations as the query set Q and never rewrite
    them, so every view is evaluated on one identical set of 1-hop queries;
  * rewrite a nested fraction p of the *remaining* relations, p up to 1.0, so
    coverage can reach "all background evidence reified" without ever shrinking
    or changing the query set;
  * candidates are restricted to the semantic entity universe and the filtered
    set is mapped from the source graph through the same translator that
    produces the queries.

Across views the query, the answer universe, the number of unobserved atoms and
the filter set are all identical. Only the encoding of the evidence changes, so
any movement in MRR is schema brittleness and not query difficulty.

T0 (relation renaming) is a hard control: ULTRA has no per-relation parameters,
so it must be *exactly* invariant. If T0 moves, the harness is broken.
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

from ultra.models import Ultra  # noqa: E402

from metrics.consistency import (  # noqa: E402
    equivalent_view_consistency, paired_bootstrap_ci, prediction_distribution_drift,
    rank_agreement,
)
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.core.kg import KG  # noqa: E402
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.inverse import RelationInversion  # noqa: E402
from schema_shift.rewrites.path_expansion import PathExpansion  # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402


def build_model(ckpt: str, device):
    rel = {"class": "RelNBFNet", "input_dim": 64, "hidden_dims": [64] * 6,
           "message_func": "distmult", "aggregate_func": "sum",
           "short_cut": True, "layer_norm": True}
    ent = {"class": "EntityNBFNet", "input_dim": 64, "hidden_dims": [64] * 6,
           "message_func": "distmult", "aggregate_func": "sum",
           "short_cut": True, "layer_norm": True}
    model = Ultra(rel_model_cfg=rel, entity_model_cfg=ent)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device)


def load_source_kg(dataset_name: str, root: str):
    from ultra import datasets as ultra_datasets
    ctor = getattr(ultra_datasets, dataset_name)
    ds = ctor(root=root)
    train, valid, test = ds[0], ds[1], ds[2]
    R = int(test.num_relations) // 2

    base = test.edge_type < R
    msg = torch.stack([test.edge_index[0][base], test.edge_type[base],
                       test.edge_index[1][base]], dim=1)
    kg = KG(triples=msg, num_nodes=int(test.num_nodes), num_relations=R,
            num_semantic_nodes=int(test.num_nodes),
            relation_names=[f"rel_{i}" for i in range(R)], name=dataset_name)

    def targets(d):
        return torch.stack([d.target_edge_index[0], d.target_edge_type,
                            d.target_edge_index[1]], dim=1)

    return kg, targets(test), torch.cat([msg, targets(valid), targets(test)], dim=0)


def pick_query_relations(eval_triples: torch.Tensor, num_relations: int, k: int) -> list[int]:
    """The K most frequent test relations. Never rewritten, so the query set is fixed."""
    counts = torch.bincount(eval_triples[:, 1], minlength=num_relations)
    return sorted(torch.topk(counts, k=min(k, num_relations)).indices.tolist())


def nested_subset_from(pool: list[int], fraction: float, seed: int) -> list[int]:
    g = torch.Generator(); g.manual_seed(seed)
    order = [pool[i] for i in torch.randperm(len(pool), generator=g).tolist()]
    return sorted(order[: int(round(fraction * len(pool)))])


def make_views(pool: list[int], seed: int, fractions: list[float], role_modes: list[str]):
    views: list[tuple[str, object]] = [("original", None)]
    views.append(("C0_relation_renaming", RelationPermutation(seed=seed)))
    views.append(("C1_relation_inversion", RelationInversion(seed=seed, fraction=1.0)))
    for f in fractions:
        S = nested_subset_from(pool, f, seed)
        for mode in role_modes:
            tag = "reif" if mode == "relation_specific" else "roleshare"
            views.append((f"T2_{tag}_p{f:g}",
                          Reification(seed=seed, scope="context", role_mode=mode,
                                      reify_relations=S)))
        views.append((f"T4_pathexp_p{f:g}",
                      PathExpansion(seed=seed, scope="context", expand_relations=S)))
    return views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--query-relations", type=int, default=10)
    ap.add_argument("--role-modes", default="relation_specific,shared_subject")
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--pdd-subsample", type=int, default=512)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    fractions = [float(x) for x in args.fractions.split(",")]
    role_modes = args.role_modes.split(",")
    torch.manual_seed(args.seed)

    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    print(f"[source] {kg.stats()}", flush=True)

    Q = pick_query_relations(eval_triples, kg.num_relations, args.query_relations)
    pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    keep = torch.isin(eval_triples[:, 1], torch.tensor(Q))
    eval_src = eval_triples[keep]
    if args.max_eval and len(eval_src) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        eval_src = eval_src[torch.randperm(len(eval_src), generator=g)[:args.max_eval]]
    print(f"[eval] {len(eval_src)}/{len(eval_triples)} test triples on {len(Q)} fixed "
          f"query relations; rewrite pool = {len(pool)} relations", flush=True)

    src_filter = FilterIndex(filter_triples)
    model = build_model(args.ckpt, device)
    src_index = Index(kg)
    n_pdd = min(args.pdd_subsample, len(eval_src))

    baseline = None
    records = []
    for view_name, rewrite in make_views(pool, args.seed, fractions, role_modes):
        t0 = time.time()
        if rewrite is None:
            view_kg, eval_view, view_filter = kg, eval_src, src_filter
            val_status, val_atoms = "identity", 0
            flipped = torch.zeros(len(eval_src), dtype=torch.bool)
        else:
            view = rewrite.transform(kg)
            if hasattr(rewrite, "bind_manifest"):
                rewrite.bind_manifest(view)
            view_kg, rel_map = view.kg, view.manifest.relation_map

            atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                     for d in ("tail", "head")]
            rep = check_answer_preservation(
                src_index, Index(view_kg), atoms,
                lambda a: rewrite.translate_query(a, rel_map))
            val_status, val_atoms = rep["status"], rep["num_atoms"]
            if val_status != "pass":
                print(f"[{view_name}] VALIDATOR FAIL -> excluded "
                      f"({rep['num_violated']}/{rep['num_atoms']})", flush=True)
                records.append({"view": view_name, "validator": "fail",
                                "num_violated": rep["num_violated"],
                                "failures": rep["failures"][:3]})
                continue

            eval_view = rewrite.map_direct_triples(eval_src, rel_map)
            assert len(eval_view) == len(eval_src)
            view_filter = FilterIndex(rewrite.map_direct_triples(filter_triples, rel_map))
            drm = rewrite.direct_relation_map(rel_map)
            flipped = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])

        data = kg_to_ultra_data(view_kg, eval_view)
        out = score_view(model, data, eval_view, eval_view, view_filter,
                         view_kg.num_semantic_nodes, device, args.batch_size,
                         flipped=flipped)
        ranks = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
        top1 = torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])

        sub = score_view(model, data, eval_view[:n_pdd], eval_view[:n_pdd], view_filter,
                         view_kg.num_semantic_nodes, device, args.batch_size,
                         keep_scores=True, flipped=flipped[:n_pdd])
        scores = torch.cat([sub["sem_tail_scores"], sub["sem_head_scores"]])

        m = ranking_metrics(ranks)
        m.update({
            "view": view_name, "validator": val_status, "validated_atoms": val_atoms,
            "mean_negatives": float(torch.cat([out["tail_negatives"],
                                               out["head_negatives"]]).float().mean()),
            "num_nodes": view_kg.num_nodes, "num_fresh_nodes": view_kg.num_fresh_nodes,
            "num_relations": view_kg.num_relations, "num_triples": view_kg.num_triples,
            "seconds": round(time.time() - t0, 1),
        })
        if baseline is None:
            baseline = {"ranks": ranks, "top1": top1, "scores": scores, "mrr": m["mrr"]}
        else:
            m["evc"] = equivalent_view_consistency(baseline["top1"], top1)
            m["pdd_js"] = prediction_distribution_drift(baseline["scores"], scores)
            m["srg_raw"] = baseline["mrr"] - m["mrr"]
            m["rel_drop_pct"] = 100.0 * (baseline["mrr"] - m["mrr"]) / baseline["mrr"]
            m.update(rank_agreement(baseline["ranks"], ranks))
            m.update(paired_bootstrap_ci(baseline["ranks"], ranks, seed=args.seed))
        records.append(m)
        extra = "" if "evc" in m else "  (reference view)"
        print(f"[{view_name}] MRR {m['mrr']:.4f}  H@1 {m['hits@1']:.4f}  "
              f"H@10 {m['hits@10']:.4f}  EVC {m.get('evc', float('nan')):.3f}  "
              f"PDD {m.get('pdd_js', float('nan')):.4f}  drop {m.get('rel_drop_pct', 0):+.1f}%"
              f"  |V| {m['num_nodes']}  ({m['seconds']}s){extra}", flush=True)

        tag = f"{args.dataset}{('_' + args.tag) if args.tag else ''}_seed{args.seed}"
        outdir = Path(args.out) / tag
        outdir.mkdir(parents=True, exist_ok=True)
        torch.save({"tail_rank": out["tail_rank"], "head_rank": out["head_rank"],
                    "top1": top1, "eval_src": eval_src},
                   outdir / f"ranks_{view_name}.pt")

    tag = f"{args.dataset}{('_' + args.tag) if args.tag else ''}_seed{args.seed}"
    outdir = Path(args.out) / tag
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(
        {"dataset": args.dataset, "checkpoint": args.ckpt, "seed": args.seed,
         "query_relations": Q, "rewrite_pool_size": len(pool),
         "fractions": fractions, "role_modes": role_modes,
         "num_eval_triples": int(len(eval_src)), "records": records}, indent=2))
    print(f"\nwrote {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
