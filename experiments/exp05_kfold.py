"""Experiment 5 -- K-fold relation partition: the whole test set, still exact.

Why this replaces the "10 fixed query relations" protocol of Experiment 1.

The context-only design needs the query relation to stay a plain edge type, so
some relations must go unrewritten. Fixing one small query set has two problems:
it throws away most of the test set, and -- as ConceptNet100k showed -- the
answer depends entirely on whether the *particular* relations left direct happen
to depend on the ones rewritten. If they do not, deleting the rewritten facts
costs nothing and there is no schema question to ask.

The fix is a partition. Split the relations into K folds. In fold k, rewrite
every relation outside fold k and evaluate on exactly the test triples whose
relation is inside it. Each test triple is scored in a view where ~(K-1)/K of the
background evidence has been re-encoded, the query stays a single hop, and the
union over folds is the complete test set.

Every fold carries its own two floors:

* DELETED -- the same relations removed rather than re-encoded. This is the
  denominator, and it is also a **precondition**: if deleting them does not
  measurably hurt, the query relations do not depend on them and the schema
  question is vacuous for that fold. Reported, never silently dropped.
* NOISE -- deleted, then replaced by the same number of fact nodes wired to
  random entities. Same node/edge/relation counts and degree profile, no
  information.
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

from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
DATA_BUILDER = None  # set in main() from --backbone
from metrics.consistency import (  # noqa: E402
    equivalent_view_consistency, paired_bootstrap_ci, prediction_distribution_drift,
)
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.rewrites.ablation import EvidenceDeletion, MatchedStructureNoise  # noqa: E402
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.inverse import RelationInversion  # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402

FLOOR_REWRITES = (EvidenceDeletion, MatchedStructureNoise)


def stratified_folds(eval_triples: torch.Tensor, num_relations: int, k: int,
                     seed: int) -> list[list[int]]:
    """Balance folds by test frequency so no fold owns all the easy queries."""
    counts = torch.bincount(eval_triples[:, 1], minlength=num_relations)
    order = torch.argsort(counts, descending=True).tolist()
    folds: list[list[int]] = [[] for _ in range(k)]
    load = [0] * k
    for r in order:
        i = min(range(k), key=lambda j: load[j])
        folds[i].append(r)
        load[i] += int(counts[r])
    g = torch.Generator(); g.manual_seed(seed)
    return [sorted(f) for f in folds]


def run_one(model, kg, eval_src, filter_triples, rewrite, device, bs, n_pdd):
    if rewrite is None:
        view_kg, eval_view = kg, eval_src
        vfilter = FilterIndex(filter_triples)
        flipped = torch.zeros(len(eval_src), dtype=torch.bool)
        status = "identity"
    else:
        view = rewrite.transform(kg)
        if hasattr(rewrite, "bind_manifest"):
            rewrite.bind_manifest(view)
        view_kg, rm = view.kg, view.manifest.relation_map
        if isinstance(rewrite, FLOOR_REWRITES):
            status = "floor-control (not answer-preserving by design)"
        else:
            atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                     for d in ("tail", "head")]
            rep = check_answer_preservation(Index(kg), Index(view_kg), atoms,
                                            lambda a: rewrite.translate_query(a, rm))
            if rep["status"] != "pass":
                return None, {"validator": "fail", "num_violated": rep["num_violated"],
                              "failures": rep["failures"][:3]}
            status = "pass"
        eval_view = rewrite.map_direct_triples(eval_src, rm)
        assert len(eval_view) == len(eval_src), "every query relation must stay direct"
        vfilter = FilterIndex(rewrite.map_direct_triples(filter_triples, rm))
        drm = rewrite.direct_relation_map(rm)
        flipped = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])

    data = DATA_BUILDER(view_kg, eval_view)
    out = score_view(model, data, eval_view, eval_view, vfilter,
                     view_kg.num_semantic_nodes, device, bs, flipped=flipped)
    sub = score_view(model, data, eval_view[:n_pdd], eval_view[:n_pdd], vfilter,
                     view_kg.num_semantic_nodes, device, bs, keep_scores=True,
                     flipped=flipped[:n_pdd])
    return ({"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
             "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]),
             "scores": torch.cat([sub["sem_tail_scores"], sub["sem_head_scores"]])},
            {"validator": status, "num_nodes": view_kg.num_nodes,
             "num_relations": view_kg.num_relations, "num_triples": view_kg.num_triples})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--backbone", default="ultra", choices=["ultra", "motif", "trix"],
                    help="message-passing backbone; motif/trix use their shipped checkpoints")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval-per-fold", type=int, default=1200)
    ap.add_argument("--role-mode", default="relation_specific")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    global DATA_BUILDER  # noqa: PLW0603
    if args.backbone == "motif":
        from schema_shift.adapters.motif_adapter import build_motif, kg_to_motif_data
        model, DATA_BUILDER = build_motif(device=device), kg_to_motif_data
    elif args.backbone == "trix":
        from schema_shift.adapters.trix_adapter import build_trix, kg_to_trix_data
        model, DATA_BUILDER = build_trix(device=device), kg_to_trix_data
    else:
        model, DATA_BUILDER = build_model(args.ckpt, device), kg_to_ultra_data
    print(f"[source] {kg.stats()}", flush=True)

    # per-view pooled rank vectors, concatenated across folds
    pooled: dict[str, list[torch.Tensor]] = {}
    pooled_top1: dict[str, list[torch.Tensor]] = {}
    fold_records = []

    for fi, Q in enumerate(folds):
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
        if len(sel) == 0:
            continue
        if args.max_eval_per_fold and len(sel) > args.max_eval_per_fold:
            g = torch.Generator(); g.manual_seed(args.seed + fi)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval_per_fold]]
        n_pdd = min(384, len(sel))
        views = [
            ("original", None),
            ("C0_renaming", RelationPermutation(seed=args.seed)),
            ("C1_inversion", RelationInversion(seed=args.seed, fraction=1.0)),
            ("FLOOR_deleted", EvidenceDeletion(seed=args.seed, delete_relations=pool)),
            ("FLOOR_noise", MatchedStructureNoise(seed=args.seed, delete_relations=pool,
                                                  role_mode=args.role_mode)),
            ("T2_reified", Reification(seed=args.seed, scope="context",
                                       role_mode=args.role_mode, reify_relations=pool)),
        ]
        base = None
        for name, rw in views:
            t0 = time.time()
            res, st = run_one(model, kg, sel, filter_triples, rw, device,
                              args.batch_size, n_pdd)
            if res is None:
                print(f"[fold {fi} {name}] VALIDATOR FAIL {st}", flush=True)
                fold_records.append({"fold": fi, "view": name, **st})
                continue
            m = ranking_metrics(res["ranks"])
            m.update({"fold": fi, "view": name, "num_query_relations": len(Q),
                      "num_rewritten_relations": len(pool), "n_triples": int(len(sel)),
                      "seconds": round(time.time() - t0, 1), **st})
            if base is None:
                base = res
            else:
                m["evc"] = equivalent_view_consistency(base["top1"], res["top1"])
                m["pdd_js"] = prediction_distribution_drift(base["scores"], res["scores"])
                m.update(paired_bootstrap_ci(base["ranks"], res["ranks"], seed=args.seed))
            fold_records.append(m)
            pooled.setdefault(name, []).append(res["ranks"])
            pooled_top1.setdefault(name, []).append(res["top1"])
            print(f"[fold {fi}/{len(folds)} {name:<14}] n={len(sel):>5} "
                  f"MRR {m['mrr']:.4f} H@10 {m['hits@10']:.4f} "
                  f"EVC {m.get('evc', float('nan')):.3f} ({m['seconds']}s)", flush=True)

    # -- pooled over the whole test set ------------------------------------
    summary = {}
    base_r = torch.cat(pooled["original"]); base_t1 = torch.cat(pooled_top1["original"])
    base_mrr = ranking_metrics(base_r)["mrr"]
    del_mrr = ranking_metrics(torch.cat(pooled["FLOOR_deleted"]))["mrr"] \
        if "FLOOR_deleted" in pooled else None
    noise_mrr = ranking_metrics(torch.cat(pooled["FLOOR_noise"]))["mrr"] \
        if "FLOOR_noise" in pooled else None
    del_ci = paired_bootstrap_ci(base_r, torch.cat(pooled["FLOOR_deleted"]), seed=args.seed) \
        if del_mrr is not None else None
    # the schema question is only meaningful where deleting the evidence measurably hurts
    evidence_matters = bool(del_ci and del_ci["ci_high"] < 0)

    print("\n=== pooled over the full test set ===")
    for name in pooled:
        r = torch.cat(pooled[name])
        m = ranking_metrics(r)
        m["view"] = name
        if name != "original":
            m["evc"] = equivalent_view_consistency(base_t1, torch.cat(pooled_top1[name]))
            m["rel_drop_pct"] = 100 * (1 - m["mrr"] / base_mrr)
            m.update(paired_bootstrap_ci(base_r, r, seed=args.seed))
            if evidence_matters and del_mrr is not None and name not in (
                    "FLOOR_deleted", "FLOOR_noise"):
                m["schema_cost_ratio"] = (base_mrr - m["mrr"]) / (base_mrr - del_mrr)
                if noise_mrr is not None and del_mrr > noise_mrr:
                    m["structure_recovery"] = (m["mrr"] - noise_mrr) / (del_mrr - noise_mrr)
        summary[name] = m
        scr = m.get("schema_cost_ratio")
        print(f"  {name:<14} MRR {m['mrr']:.4f}  H@1 {m['hits@1']:.4f}  "
              f"H@10 {m['hits@10']:.4f}  EVC {m.get('evc', float('nan')):.3f}  "
              f"drop {m.get('rel_drop_pct', 0):+.1f}%"
              + (f"  SCR {scr:.2f}" if scr is not None else "")
              + f"  n={m['n']}")
    print(f"\n  evidence-dependence precondition "
          f"({'MET' if evidence_matters else 'NOT MET'}): deleting the rewritten "
          f"relations changes MRR by {del_ci['delta_mrr']:+.4f} "
          f"[{del_ci['ci_low']:+.4f}, {del_ci['ci_high']:+.4f}]"
          if del_ci else "")
    if not evidence_matters:
        print("  -> the query relations do not measurably depend on the rewritten ones "
              "on this dataset; SCR is undefined and is not reported.")

    # The filename must encode everything that changes the numbers. An earlier
    # version keyed only on dataset/folds/seed, so a 150-per-fold run silently
    # overwrote the full-test-set result for the same dataset.
    ck = Path(args.ckpt).stem if args.backbone == "ultra" else args.backbone
    cap = f"n{args.max_eval_per_fold}" if args.max_eval_per_fold else "full"
    out = Path(args.out) / f"{args.dataset}_kfold{args.folds}_{ck}_{cap}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "folds": folds,
                               "evidence_dependence": del_ci,
                               "evidence_matters": evidence_matters,
                               "pooled": summary, "per_fold": fold_records}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
