"""Experiment 8 -- can adaptation recover what the re-encoding costs?

The objection Experiment 5 cannot answer on its own:

    "ULTRA was pretrained on graphs written in the direct style. Of course it
     does worse on a reified one -- that is distribution shift, not a
     representational limit."

So measure both. For one fold of the relation partition, fine-tune the *same*
checkpoint for the *same* number of steps on the original view and on the
rewritten view, and evaluate each on the view it was trained on:

    A  zero-shot   -> original     the reference
    B  zero-shot   -> rewritten    the brittleness number from Experiment 5
    C  fine-tuned  -> original     ceiling for the canonical encoding
    D  fine-tuned  -> rewritten    ceiling for the re-encoding

Two quantities follow, and they say different things:

    recoverable      = D - B   how much of the gap adaptation buys back
    intrinsic_cost   = C - D   what remains after adaptation: the part of the
                               gap that is a property of the encoding and the
                               architecture, not of the pretraining distribution

If D is close to C the re-encoding is just as learnable and the whole gap is
transfer brittleness -- the strongest version of our claim, and the one that
makes a learned schema-invariance objective the right fix. If D stays well below
C the encoding is intrinsically harder for a depth-limited message-passing model,
which is a different (and also publishable) finding, and it is the one predicted
by the receptive-field argument.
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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from ultra import tasks  # noqa: E402

from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from metrics.consistency import paired_bootstrap_ci  # noqa: E402
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)
from schema_shift.rewrites.base import Atom  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index, check_answer_preservation  # noqa: E402


def finetune(model, data, train_targets, device, steps, batch_size, lr,
             num_negative=64, adv_temp=1.0, log_every=100):
    """ULTRA's own objective: strict negative sampling + adversarially weighted BCE."""
    model = model.train()
    opt = optim.AdamW(model.parameters(), lr=lr)
    data = data.to(device)
    trips = train_targets.to(device)
    losses = []
    g = torch.Generator(device="cpu"); g.manual_seed(0)
    for step in range(steps):
        idx = torch.randint(0, len(trips), (batch_size,), generator=g)
        batch = trips[idx.to(device)]
        # ULTRA batch layout is (h, t, r)
        batch = torch.stack([batch[:, 0], batch[:, 2], batch[:, 1]], dim=1)
        batch = tasks.negative_sampling(data, batch, num_negative, strict=True)
        pred = model(data, batch)
        target = torch.zeros_like(pred); target[:, 0] = 1
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        w = torch.ones_like(pred)
        if adv_temp > 0:
            with torch.no_grad():
                w[:, 1:] = F.softmax(pred[:, 1:] / adv_temp, dim=-1)
        else:
            w[:, 1:] = 1.0 / num_negative
        loss = ((loss * w).sum(-1) / w.sum(-1)).mean()
        loss.backward(); opt.step(); opt.zero_grad()
        losses.append(float(loss))
        if log_every and step % log_every == 0:
            print(f"      step {step:>5}  bce {sum(losses[-log_every:])/len(losses[-log_every:]):.4f}",
                  flush=True)
    return model.eval(), float(sum(losses[-100:]) / max(len(losses[-100:]), 1))


def build_view(kg, rw, train_src, eval_src, filter_triples):
    if rw is None:
        return (kg, train_src, eval_src, FilterIndex(filter_triples),
                torch.zeros(len(eval_src), dtype=torch.bool))
    view = rw.transform(kg)
    if hasattr(rw, "bind_manifest"):   # RelationInversion translates via its manifest
        rw.bind_manifest(view)
    rm = view.manifest.relation_map
    atoms = [Atom(int(h), int(r), d) for h, r, _ in eval_src.tolist()
             for d in ("tail", "head")]
    rep = check_answer_preservation(Index(kg), Index(view.kg), atoms,
                                    lambda a: rw.translate_query(a, rm))
    assert rep["status"] == "pass", rep["failures"][:2]
    drm = rw.direct_relation_map(rm)
    return (view.kg,
            rw.map_direct_triples(train_src, rm),
            rw.map_direct_triples(eval_src, rm),
            FilterIndex(rw.map_direct_triples(filter_triples, rm)),
            torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]]))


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
    ap.add_argument("--fold", type=int, default=0, help="which fold to train on")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-eval", type=int, default=1200)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)
    kg, eval_triples, filter_triples = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(eval_triples, kg.num_relations, args.folds, args.seed)
    Q = folds[args.fold]
    pool = [r for r in range(kg.num_relations) if r not in set(Q)]

    # training targets: query-relation edges of the message graph (the train split)
    train_src = kg.triples[torch.isin(kg.triples[:, 1], torch.tensor(Q))]
    sel = eval_triples[torch.isin(eval_triples[:, 1], torch.tensor(Q))]
    if args.max_eval and len(sel) > args.max_eval:
        g = torch.Generator(); g.manual_seed(args.seed)
        sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval]]
    print(f"[source] {kg.stats()}")
    print(f"[fold {args.fold}] {len(Q)} query relations, {len(pool)} rewritten, "
          f"{len(train_src)} train targets, {len(sel)} test triples", flush=True)

    views = {
        "original": None,
        "reified": Reification(seed=args.seed, scope="context", reify_relations=pool),
    }
    built = {k: build_view(kg, v, train_src, sel, filter_triples) for k, v in views.items()}

    records = {}
    zero = build_model(args.ckpt, device)
    for name, (vkg, vtrain, vev, vf, fl) in built.items():
        data = kg_to_ultra_data(vkg, vev)
        out = score_view(zero, data, vev, vev, vf, vkg.num_semantic_nodes,
                         device, args.eval_batch_size, flipped=fl)
        r = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
        records[f"zeroshot_{name}"] = {**ranking_metrics(r), "ranks": r}
        print(f"  zero-shot   -> {name:<9} MRR {records[f'zeroshot_{name}']['mrr']:.4f}", flush=True)

    for name, (vkg, vtrain, vev, vf, fl) in built.items():
        t0 = time.time()
        print(f"  fine-tuning on {name} for {args.steps} steps ...", flush=True)
        m = build_model(args.ckpt, device)
        data = kg_to_ultra_data(vkg, vtrain)
        m, final_loss = finetune(m, data, vtrain, device, args.steps,
                                 args.batch_size, args.lr)
        eval_data = kg_to_ultra_data(vkg, vev)
        out = score_view(m, eval_data, vev, vev, vf, vkg.num_semantic_nodes,
                         device, args.eval_batch_size, flipped=fl)
        r = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
        records[f"finetuned_{name}"] = {**ranking_metrics(r), "ranks": r,
                                        "final_bce": final_loss,
                                        "seconds": round(time.time() - t0, 1)}
        print(f"  fine-tuned  -> {name:<9} MRR {records[f'finetuned_{name}']['mrr']:.4f} "
              f"(bce {final_loss:.4f}, {records[f'finetuned_{name}']['seconds']}s)", flush=True)

    A = records["zeroshot_original"]["mrr"]
    B = records["zeroshot_reified"]["mrr"]
    C = records["finetuned_original"]["mrr"]
    D = records["finetuned_reified"]["mrr"]
    analysis = {
        "A_zeroshot_original": A, "B_zeroshot_reified": B,
        "C_finetuned_original": C, "D_finetuned_reified": D,
        "zeroshot_gap": A - B,
        "recoverable_by_adaptation": D - B,
        "intrinsic_encoding_cost": C - D,
        "fraction_recoverable": (D - B) / (A - B) if A > B else None,
        "ci_finetuned_orig_vs_reified": paired_bootstrap_ci(
            records["finetuned_original"]["ranks"],
            records["finetuned_reified"]["ranks"], seed=args.seed),
    }
    print("\n=== decomposition ===")
    print(f"  A zero-shot  original : {A:.4f}")
    print(f"  B zero-shot  reified  : {B:.4f}   (zero-shot gap {A-B:+.4f})")
    print(f"  C fine-tuned original : {C:.4f}")
    print(f"  D fine-tuned reified  : {D:.4f}")
    print(f"  recoverable by adaptation : {D-B:+.4f}")
    print(f"  intrinsic encoding cost   : {C-D:+.4f}"
          f"   [{analysis['ci_finetuned_orig_vs_reified']['ci_low']:+.4f}, "
          f"{analysis['ci_finetuned_orig_vs_reified']['ci_high']:+.4f}]")

    out = Path(args.out) / f"{args.dataset}_viewtrain_fold{args.fold}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "dataset": args.dataset, "fold": args.fold, "steps": args.steps, "lr": args.lr,
        "metrics": {k: {kk: vv for kk, vv in v.items() if kk != "ranks"}
                    for k, v in records.items()},
        "analysis": analysis}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
