"""Experiment 17 -- does the latent state encode WHICH schema it saw?

Representation-level test (plan §13, 10C). Take ULTRA's final query-conditioned
node states for the same semantic query in the original view and in a rewritten
view, restricted to the semantic entity block. Train a logistic-regression probe
to predict the *view* from the state; a schema-invariant representation should
make the probe fail (accuracy ~50%), a schema-entangled one should make it easy.

Two probes, so "the probe can tell" is not confused with "the probe can tell
because the graph has more nodes":

    view probe     original vs reified, on the same semantic candidate's state
    control probe  original vs C0-renamed -- the same graph, relabelled -- which
                   a correct probe must NOT be able to separate (null accuracy)

Also reports the answer-information probe: from the same state, can a probe
recover whether the candidate is the true answer? If schema is decodable but
answers are not, the representation has kept the nuisance and lost the signal.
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

from ultra import tasks  # noqa: E402

from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.adapters.ultra_adapter import kg_to_ultra_data  # noqa: E402
from schema_shift.rewrites.permutation import RelationPermutation  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402


@torch.no_grad()
def latent_states(model, data, triples_view, device, num_semantic, k_neg=15, seed=0):
    """Final node features (pre-MLP) for the positive + k random semantic candidates."""
    g = torch.Generator(); g.manual_seed(seed)
    feats, is_pos = [], []
    for start in range(0, len(triples_view), 8):
        tv = triples_view[start:start + 8].to(device)
        negs = torch.randint(0, num_semantic, (len(tv), k_neg), generator=g).to(device)
        cands = torch.cat([tv[:, 2:3], negs], dim=1)
        batch = torch.stack([tv[:, 0:1].expand_as(cands), cands,
                             tv[:, 1:2].expand_as(cands)], dim=-1)
        h, t, r = batch.unbind(-1)
        rel = model.relation_model(data.relation_graph, query=r[:, 0])
        em = model.entity_model
        em.query = rel
        for layer in em.layers:
            layer.relation = rel
        h2, t2, r2 = em.negative_sample_to_tail(h, t, r, num_direct_rel=data.num_relations // 2)
        out = em.bellmanford(data, h2[:, 0], r2[:, 0])["node_feature"]  # (B, N, D)
        idx = t2.unsqueeze(-1).expand(-1, -1, out.shape[-1])
        f = out.gather(1, idx)  # (B, 1+k, D)
        feats.append(f.flatten(0, 1).cpu())
        lab = torch.zeros(len(tv), 1 + k_neg); lab[:, 0] = 1
        is_pos.append(lab.flatten())
    return torch.cat(feats), torch.cat(is_pos)


def probe_accuracy(X, y, seed=0, epochs=300):
    """Held-out accuracy of a linear probe (logistic regression) with a 50/50 split."""
    g = torch.Generator(); g.manual_seed(seed)
    n = len(y); perm = torch.randperm(n, generator=g)
    tr, te = perm[: n // 2], perm[n // 2:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=epochs, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xn[tr] @ w + b, y[tr]) \
            + 1e-3 * (w * w).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        pred = (Xn[te] @ w + b > 0).float()
        return float((pred == y[te]).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--max-eval", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    kg, ev, ft = load_source_kg(args.dataset, args.root)
    folds = stratified_folds(ev, kg.num_relations, 5, args.seed)
    Q = folds[args.fold]; pool = [r for r in range(kg.num_relations) if r not in set(Q)]
    sel = ev[torch.isin(ev[:, 1], torch.tensor(Q))][: args.max_eval]
    model = build_model(args.ckpt, device).eval()
    ns = kg.num_semantic_nodes

    views = {"original": None,
             "C0_renamed": RelationPermutation(seed=args.seed),
             "T2_reified": Reification(seed=args.seed, scope="context", reify_relations=pool)}
    Z, P = {}, {}
    for name, rw in views.items():
        if rw is None:
            vkg, tv = kg, sel
        else:
            view = rw.transform(kg); rm = view.manifest.relation_map
            vkg, tv = view.kg, rw.map_direct_triples(sel, rm)
        data = kg_to_ultra_data(vkg, tv).to(device)
        Z[name], P[name] = latent_states(model, data, tv, device, ns, seed=args.seed)
        print(f"  [{name}] states {tuple(Z[name].shape)}", flush=True)

    res = {}
    for a, b in [("original", "C0_renamed"), ("original", "T2_reified")]:
        X = torch.cat([Z[a], Z[b]]); y = torch.cat([torch.zeros(len(Z[a])), torch.ones(len(Z[b]))])
        res[f"view_probe_{a}_vs_{b}"] = probe_accuracy(X, y, args.seed)
    for name in views:
        res[f"answer_probe_{name}"] = probe_accuracy(Z[name], P[name], args.seed)
    print("\n=== linear probes on ULTRA's final query-conditioned candidate states ===")
    print(f"  view probe  original vs C0-renamed (must be ~0.5): {res['view_probe_original_vs_C0_renamed']:.3f}")
    print(f"  view probe  original vs T2-reified              : {res['view_probe_original_vs_T2_reified']:.3f}")
    for name in views:
        print(f"  answer probe on {name:<11}: {res[f'answer_probe_{name}']:.3f}  (chance {1/16:.3f} pos-rate; majority {15/16:.3f})")
    out = Path(args.out) / f"{args.dataset}_probe_fold{args.fold}_seed{args.seed}.json"
    out.write_text(json.dumps(res, indent=2)); print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
