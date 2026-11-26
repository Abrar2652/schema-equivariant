"""Experiment 15 -- SchemaPetals: FLOCK's own expressivity diagnostic, re-encoded.

PETALS (FLOCK §5.1) is built so that every instance has a non-trivial relation
automorphism: swapping the two relations that colour one petal yields an
isomorphic KG. A model computing deterministic relation invariants therefore
cannot separate the two candidate targets (s, r0, t1) / (s, r0, t2) and scores 50%;
FLOCK's probabilistic invariance lets it reach 100%.

SchemaPetals keeps the instance and the query (stem relation r0 stays a plain
edge) and **reifies the petal relations** -- exactly the context-only rewrite
used everywhere else. The knowledge is unchanged; the automorphism is unchanged
(it now swaps role relations instead of petal relations); only the encoding of
the petals changes. So:

    solves PETALS  and  solves SchemaPetals  -> expressive AND schema-robust
    solves PETALS  but  fails SchemaPetals   -> expressivity bought by a mechanism
                                                that is tied to one encoding

An instance is "solved" if score(s, r0, t1) > score(s, r0, t2). We report the
solve rate on the original instances and on their reified views, plus how often
the model's *decision* flips between the two (the per-instance EVC analogue).

Zero-shot with the released checkpoints first; the paper's numbers are from
models trained on PETALS, so we also expose ``--train`` to fine-tune each model
on the original instances and re-test on the reified ones.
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
sys.path.insert(0, str(ROOT / "third_party" / "flock"))

from experiments.exp01_brittleness import build_model  # noqa: E402
from schema_shift.adapters.flock_adapter import build_flock, kg_to_flock_data  # noqa: E402
from schema_shift.adapters.ultra_adapter import kg_to_ultra_data  # noqa: E402
from schema_shift.core.kg import KG  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from schema_shift.validate.symbolic import Index  # noqa: E402

_gp = ROOT / "third_party" / "flock" / "generate_petals.py"
_ns: dict = {}
exec(compile(_gp.read_text(), str(_gp), "exec"), _ns)  # reuse their generator verbatim
create_instance = _ns["create_instance"]

CONFIGS = [
    [[1, 2], [2, 1]],
    [[1, 2], [2, 3], [3, 1]],
    [[1, 2], [2, 3], [3, 4], [4, 1]],
    [[1, 2], [2, 3], [3, 4], [4, 5], [5, 1]],
    [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 1]],
    [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 1]],
    [[1, 2], [1, 3], [2, 1], [2, 3], [3, 1], [3, 2]],
    [[1, 2], [1, 3], [2, 1], [2, 3], [3, 1], [3, 2], [2, 4], [4, 1], [4, 2], [4, 3], [3, 4], [1, 4]],
    [[1, 2], [1, 3], [2, 3], [2, 4], [3, 4], [3, 1], [4, 1], [4, 2]],
    [[1, 3], [3, 1], [2, 4], [4, 2]],
    [[1, 3], [3, 1], [2, 4], [4, 2], [5, 6], [6, 5]],
]


def instance_to_kg(inst) -> tuple[KG, torch.Tensor]:
    tri = torch.stack([inst.edge_index[0], inst.edge_type, inst.edge_index[1]], dim=1)
    R = int(inst.num_relations)
    kg = KG(triples=tri, num_nodes=int(inst.num_nodes), num_relations=R,
            num_semantic_nodes=int(inst.num_nodes),
            relation_names=[f"r{i}" for i in range(R)], name="petals")
    return kg, inst.test_triplets  # rows (h, t, r) with r=0; first is TRUE, second FALSE


@torch.no_grad()
def score_pair_ultra(model, kg, pair, device):
    data = kg_to_ultra_data(kg, torch.tensor([[int(pair[0][0]), 0, int(pair[0][1])]])).to(device)
    batch = torch.tensor([[[int(pair[0][0]), int(pair[0][1]), 0],
                           [int(pair[1][0]), int(pair[1][1]), 0]]], device=device)
    return model(data, batch)[0].tolist()


@torch.no_grad()
def score_pair_flock(model, kg, pair, device, seed):
    torch.manual_seed(seed)
    data = kg_to_flock_data(kg, torch.tensor([[int(pair[0][0]), 0, int(pair[0][1])]]), device=device).to(device)
    data.device = device
    batch = torch.tensor([[[int(pair[0][0]), int(pair[0][1]), 0],
                           [int(pair[1][0]), int(pair[1][1]), 0]]], device=device)
    return model(data, batch)[0].tolist()


def train_on_petals(model, instances, kind, device, steps, lr, seed):
    """Fine-tune on the ORIGINAL instances only: score(s,r0,t1) > score(s,r0,t2).

    This is FLOCK's own protocol for Table 1 (train on PETALS, test on PETALS).
    We then test the trained model on the reified instances it has never seen.
    Instances are split 50/50 by index parity: even -> train, odd -> test, so
    the solve rates below are on held-out instances of the same generator.
    """
    import torch.nn.functional as F
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator(); g.manual_seed(seed)
    train_ids = [i for i in range(len(instances)) if i % 2 == 0]
    model.train()
    for step in range(steps):
        i = train_ids[int(torch.randint(0, len(train_ids), (1,), generator=g))]
        kg, pair = instance_to_kg(instances[i])
        if kind == "ultra":
            data = kg_to_ultra_data(kg, torch.tensor([[int(pair[0][0]), 0, int(pair[0][1])]])).to(device)
        else:
            data = kg_to_flock_data(kg, torch.tensor([[int(pair[0][0]), 0, int(pair[0][1])]]), device=device).to(device)
            data.device = device
        batch = torch.tensor([[[int(pair[0][0]), int(pair[0][1]), 0],
                               [int(pair[1][0]), int(pair[1][1]), 0]]], device=device)
        pred = model(data, batch)  # (1, 2): [true, false]
        target = torch.tensor([[1.0, 0.0]], device=device)
        loss = F.binary_cross_entropy_with_logits(pred, target)
        loss.backward(); opt.step(); opt.zero_grad()
        if step % 200 == 0:
            print(f"      [{kind}] step {step} loss {float(loss):.4f}", flush=True)
    return model.eval(), [i for i in range(len(instances)) if i % 2 == 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", action="store_true", help="fine-tune on original PETALS first")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ultra-ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--flock-ckpt", default=str(ROOT / "third_party" / "flock" / "checkpoints" / "flock_entity.pth"))
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)

    instances = [create_instance(c, cs, tl) for c in CONFIGS for tl in (1, 2, 3, 4) for cs in (2, 3, 4, 5, 6)]
    print(f"[petals] {len(instances)} instances (paper: 220)", flush=True)

    ultra = build_model(args.ultra_ckpt, device).eval()
    flock = build_flock(args.flock_ckpt, device, walk_num=16, test_samples=16)
    test_ids = list(range(len(instances)))
    if args.train:
        ultra, test_ids = train_on_petals(ultra, instances, "ultra", device, args.steps, args.lr, args.seed)
        flock, test_ids = train_on_petals(flock, instances, "flock", device, args.steps, args.lr, args.seed)
        flock.eval()
        print(f"[petals] trained on {len(instances) - len(test_ids)} instances, "
              f"testing on {len(test_ids)} held-out", flush=True)

    res = {"ultra": {"orig": [], "reif": []}, "flock": {"orig": [], "reif": []}}
    for i, inst in enumerate(instances):
        if i not in set(test_ids):
            continue
        kg, pair = instance_to_kg(inst)
        # context-only: reify every petal relation, keep the stem relation r0 direct
        petal_rels = [r for r in range(kg.num_relations) if r != 0]
        view = Reification(seed=args.seed, scope="context", reify_relations=petal_rels).transform(kg)
        vkg = view.kg
        # the query (s, r0, ?) is untouched and its answer set is preserved by construction
        assert Index(kg).run(__import__("schema_shift.rewrites.base", fromlist=["TranslatedQuery"])
                             .TranslatedQuery(int(pair[0][0]), [(0, False)])) == \
            Index(vkg).run(__import__("schema_shift.rewrites.base", fromlist=["TranslatedQuery"])
                           .TranslatedQuery(int(pair[0][0]), [(0, False)]))
        for mname, fn in (("ultra", lambda k: score_pair_ultra(ultra, k, pair, device)),
                          ("flock", lambda k: score_pair_flock(flock, k, pair, device, args.seed + i))):
            so = fn(kg); sr = fn(vkg)
            res[mname]["orig"].append(so[0] > so[1])
            res[mname]["reif"].append(sr[0] > sr[1])
        if i % 40 == 0:
            print(f"  {i}/{len(instances)}", flush=True)

    summary = {}
    print(f"\n=== SchemaPetals ({'trained on original PETALS' if args.train else 'zero-shot, released checkpoints'}) ===")
    print(f"| {'model':<6} | {'PETALS solve':>12} | {'SchemaPetals solve':>18} | {'decision flips':>14} |")
    for m, d in res.items():
        o = torch.tensor(d["orig"]); r = torch.tensor(d["reif"])
        summary[m] = {"petals_solve": float(o.float().mean()),
                      "schemapetals_solve": float(r.float().mean()),
                      "decision_flip_rate": float((o != r).float().mean()),
                      "n": int(len(o))}
        print(f"| {m:<6} | {summary[m]['petals_solve']:>11.1%} | "
              f"{summary[m]['schemapetals_solve']:>17.1%} | "
              f"{summary[m]['decision_flip_rate']:>13.1%} |")
    print("\nchance is 50%; the paper's trained-on-PETALS numbers are ULTRA 50% / FLOCK 100%.")
    out = Path(args.out) / f"schemapetals_{'trained' if args.train else 'zeroshot'}_seed{args.seed}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
