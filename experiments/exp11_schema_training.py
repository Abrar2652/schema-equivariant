"""Experiment 11 -- does a schema-consistency objective beat plain augmentation?

The audit's amended spine puts this after the baselines for a reason: by now we
know (Experiment 7) that a structural normaliser inverts a *uniform*
synthetic reification exactly, so the learned method is only justified in the
regimes where that normaliser degrades -- heterogeneous encodings, partial
recognition, and motifs it has not been told about. This experiment is therefore
built around **held-out** rewrite families, not the ones it trains on.

Training views (seen): reification of one relation subset.
Evaluation views (unseen): mixed local schema, and reification with a role
encoding never trained on.

Objectives, each a strict superset of the last, so the ablation is the experiment:

    zeroshot   no training at all
    aug        QA loss on the original AND the rewritten views. This is the
               "your method is just data augmentation" baseline, and it has to be
               beaten on the held-out views, not on the trained ones.
    pc         aug + Jensen-Shannon consistency between aligned answer
               distributions across answer-preserving views
    pc_neg     pc + a margin against a meaning-changing rewrite, so invariance
               cannot be achieved by ignoring structure

Candidate alignment is exact: negatives are drawn once from the shared semantic
entity universe and reused verbatim in every view, so the score vectors being
compared are over identical answers.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch import optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from metrics.consistency import equivalent_view_consistency, paired_bootstrap_ci  # noqa: E402
from models.losses import combined  # noqa: E402
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.mixed import MixedSchema  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402


class ViewBundle:
    """A rewritten view plus everything needed to train and score on it."""

    def __init__(self, name, kg, rewrite, train_src, eval_src, filter_triples,
                 validate=True):
        self.name = name
        if rewrite is None:
            self.kg, self.train, self.eval = kg, train_src, eval_src
            self.filter = FilterIndex(filter_triples)
            self.flipped = torch.zeros(len(eval_src), dtype=torch.bool)
        else:
            view = rewrite.transform(kg)
            if hasattr(rewrite, "bind_manifest"):
                rewrite.bind_manifest(view)
            rm = view.manifest.relation_map
            if validate:
                atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
                         for d in ("tail", "head")]
                rep = check_answer_preservation(Index(kg), Index(view.kg), atoms,
                                                lambda a: rewrite.translate_query(a, rm))
                assert rep["status"] == "pass", (name, rep["failures"][:2])
            drm = rewrite.direct_relation_map(rm)
            assert not any(inv for _, inv in drm.values()), \
                f"{name}: training alignment assumes no head/tail flip"
            self.kg = view.kg
            self.train = rewrite.map_direct_triples(train_src, rm)
            self.eval = rewrite.map_direct_triples(eval_src, rm)
            self.filter = FilterIndex(rewrite.map_direct_triples(filter_triples, rm))
            self.flipped = torch.zeros(len(eval_src), dtype=torch.bool)
        self.data = kg_to_ultra_data(self.kg, self.eval)
        self.train_data = kg_to_ultra_data(self.kg, self.train)
        self.rel_of_src = None

    def to(self, device):
        self.data = self.data.to(device)
        self.train_data = self.train_data.to(device)
        return self


def sample_negatives(filter_index, batch_src, num_semantic, num_negative, generator):
    """Negatives drawn once from the shared semantic universe, reused in every view."""
    B = batch_src.shape[0]
    cand = torch.randint(0, num_semantic, (B, num_negative), generator=generator)
    for i, (h, r, _t) in enumerate(batch_src.tolist()):
        true = filter_index.tails.get((h, r), ())
        if true:
            bad = torch.isin(cand[i], torch.tensor(sorted(true)))
            if bad.any():  # resample the collisions once; a residual collision only
                cand[i][bad] = torch.randint(0, num_semantic, (int(bad.sum()),),
                                             generator=generator)  # weakens the negative
    return cand


def train(model, views, corrupted_view, train_src, src_filter, num_semantic,
          weights, device, steps, batch_size, lr, num_negative=32, log_every=200):
    model = model.train()
    opt = optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator(); g.manual_seed(0)
    hist = []
    for step in range(steps):
        idx = torch.randint(0, len(train_src), (batch_size,), generator=g)
        bsrc = train_src[idx]
        negs = sample_negatives(src_filter, bsrc, num_semantic, num_negative, g)
        cands = torch.cat([bsrc[:, 2:3], negs], dim=1).to(device)  # (B, 1+K)

        preds = {}
        for v in list(views) + ([corrupted_view] if corrupted_view else []):
            tri = v.train[idx].to(device)
            h = tri[:, 0].unsqueeze(-1).expand_as(cands)
            r = tri[:, 1].unsqueeze(-1).expand_as(cands)
            batch = torch.stack([h, cands, r], dim=-1)  # (B, 1+K, 3) as (h, t, r)
            preds[v.name] = model(v.train_data, batch)

        loss, parts = combined(preds, weights, anchor=views[0].name,
                               corrupted=corrupted_view.name if corrupted_view else None)
        loss.backward(); opt.step(); opt.zero_grad()
        hist.append(parts)
        if log_every and step % log_every == 0:
            print("      step %5d  " % step +
                  "  ".join(f"{k} {v:.4f}" for k, v in parts.items()), flush=True)
    return model.eval(), hist[-1] if hist else {}


def evaluate(model, bundle, device, bs, num_semantic):
    out = score_view(model, bundle.data, bundle.eval, bundle.eval, bundle.filter,
                     num_semantic, device, bs, flipped=bundle.flipped)
    return {"ranks": torch.cat([out["sem_tail_rank"], out["sem_head_rank"]]),
            "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-eval", type=int, default=800)
    ap.add_argument("--configs", default="zeroshot,aug,pc,pc_neg")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    Q = folds[args.fold]
    pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    train_src = kg.triples[torch.isin(kg.triples[:, 1], torch.tensor(Q))]
    sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
    if args.max_eval and len(sel) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval]]
    print(f"[source] {kg.stats()}")
    print(f"[fold {args.fold}] {len(Q)} query relations, {len(pool)} rewritten, "
          f"{len(train_src)} train targets, {len(sel)} eval triples", flush=True)

    mk = lambda n, rw: ViewBundle(n, kg, rw, train_src, sel, filter_triples).to(device)  # noqa: E731
    seen = [mk("original", None),
            mk("T2_reified", Reification(seed=args.seed, scope="context",
                                         reify_relations=pool))]
    corrupted = mk("CORRUPT_noise", __import__(
        "schema_shift.rewrites.ablation", fromlist=["MatchedStructureNoise"]
    ).MatchedStructureNoise(seed=args.seed + 7, delete_relations=pool))
    heldout = {
        "HELDOUT_mixed": mk("HELDOUT_mixed",
                            MixedSchema(seed=args.seed + 3, rewrite_relations=pool)),
        "HELDOUT_roleshare": mk("HELDOUT_roleshare",
                                Reification(seed=args.seed + 5, scope="context",
                                            role_mode="shared_subject",
                                            reify_relations=pool)),
    }
    src_filter = FilterIndex(filter_triples)
    ns = kg.num_semantic_nodes

    CONFIGS = {
        "zeroshot": None,
        "aug":    {"qa": 1.0, "qa_views": 1.0},
        "pc":     {"qa": 1.0, "qa_views": 1.0, "pred": 1.0},
        "pc_neg": {"qa": 1.0, "qa_views": 1.0, "pred": 1.0, "neg": 1.0},
    }
    records, ranks_by = {}, {}
    for cfg_name in args.configs.split(","):
        w = CONFIGS[cfg_name]
        t0 = time.time()
        model = build_model(args.ckpt, device)
        final = {}
        if w is not None:
            print(f"  [{cfg_name}] training {args.steps} steps  weights={w}", flush=True)
            model, final = train(model, seen, corrupted if w.get("neg") else None,
                                 train_src, src_filter, ns, w, device,
                                 args.steps, args.batch_size, args.lr)
        row = {}
        for bname, b in [("original", seen[0]), ("T2_reified_seen", seen[1]),
                         *heldout.items()]:
            res = evaluate(model, b, device, args.eval_batch_size, ns)
            row[bname] = {**ranking_metrics(res["ranks"]), "_ranks": res["ranks"],
                          "_top1": res["top1"]}
        base_top1 = row["original"]["_top1"]
        for bname in row:
            if bname != "original":
                row[bname]["evc"] = equivalent_view_consistency(base_top1, row[bname]["_top1"])
        records[cfg_name] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                             for k, v in row.items()}
        records[cfg_name]["_final_loss"] = final
        records[cfg_name]["_seconds"] = round(time.time() - t0, 1)
        ranks_by[cfg_name] = {k: v["_ranks"] for k, v in row.items()}
        print(f"  [{cfg_name}] " + "  ".join(
            f"{k}={row[k]['mrr']:.4f}/EVC{row[k].get('evc', float('nan')):.2f}"
            for k in row) + f"  ({records[cfg_name]['_seconds']}s)", flush=True)

    print("\n=== summary (held-out views are the ones that matter) ===")
    cols = ["original", "T2_reified_seen", "HELDOUT_mixed", "HELDOUT_roleshare"]
    print(f"| {'config':<10} | " + " | ".join(f"{c:>17}" for c in cols) + " |")
    for cfg_name, row in records.items():
        print(f"| {cfg_name:<10} | " + " | ".join(
            f"{row[c]['mrr']:.4f} /{row[c].get('evc', float('nan')):5.2f}" for c in cols) + " |")
    if "aug" in ranks_by and "pc_neg" in ranks_by:
        for c in ["HELDOUT_mixed", "HELDOUT_roleshare"]:
            ci = paired_bootstrap_ci(ranks_by["aug"][c], ranks_by["pc_neg"][c], seed=args.seed)
            print(f"  pc_neg vs aug on {c}: delta MRR {ci['delta_mrr']:+.4f} "
                  f"[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]")

    out = Path(args.out) / f"{args.dataset}_schematrain_fold{args.fold}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "fold": args.fold,
                               "steps": args.steps, "lr": args.lr,
                               "records": records}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
