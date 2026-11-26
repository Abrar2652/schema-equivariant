"""Do schema rewrites break *complex logical* query answering? (UltraQuery)

Same context-only protocol as the simple-query diagnosis (Experiment 5), lifted to
conjunctive/disjunctive queries: partition the base relations into K folds; for fold
k, evaluate only those test queries whose every projection uses a fold-k relation, and
rewrite the background evidence (all relations outside fold k). The rewrite is
answer-preserving for the evaluated queries by construction, so any movement is the
model reacting to the encoding rather than to the facts.

Views: original, T2 reified, FLOOR deleted, FLOOR matched noise -- as in Table 1.
Metrics: MRR / H@k over the hard answers (UltraQuery's own ranking code) and EVC,
the fraction of queries whose top-1 answer is unchanged.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from torch.utils import data as torch_data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultra"))

from ultra import datasets_query, query_utils          # noqa: E402
from ultra.query_utils import Query                    # noqa: E402
from ultra.tasks import build_relation_graph           # noqa: E402
from ultra.models import Ultra                         # noqa: E402
from ultra.ultraquery import UltraQuery                # noqa: E402
from schema_shift.adapters import query_graph_rewrites as QR  # noqa: E402


def build_model(ckpt, device):
    cfg = dict(class_="RelNBFNet", input_dim=64, hidden_dims=[64] * 6,
               message_func="distmult", aggregate_func="sum", short_cut=True, layer_norm=True)
    rel = {k.rstrip("_"): v for k, v in cfg.items() if k != "class_"}
    ent = dict(rel); ent["class"] = "QueryNBFNet"
    m = UltraQuery(model=Ultra(rel_model_cfg={**rel, "class": "RelNBFNet"},
                               entity_model_cfg=ent),
                   logic="product", dropout_ratio=0.25, threshold=0.0, more_dropout=0.0)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(state["model"])
    return m.to(device).eval()


def query_relations(q):
    """Base relations referenced by a query's projections."""
    out = set()
    for op in q:
        o = Query(op)
        if o.is_projection():
            out.add(int(o.get_operand()) // 2)
    return out


def select(dataset, fold_rels, id2type, max_per_type):
    """Test queries whose every projection stays inside the fold."""
    _, _, test = dataset.split()
    picked, per_type = [], {}
    for i in range(len(test)):
        e = test[i]
        if not query_relations(e["query"]) <= fold_rels:
            continue
        t = id2type[int(e["type"])]
        if per_type.get(t, 0) >= max_per_type:
            continue
        per_type[t] = per_type.get(t, 0) + 1
        picked.append(e)
    return picked, per_type


@torch.no_grad()
def score(model, graph, items, device, batch_size, num_semantic):
    """Rank with UltraQuery's own filtered protocol, so numbers stay comparable to the
    published table; predictions are sliced to the real-entity block first."""
    loader = torch_data.DataLoader(items, batch_size)
    ranks, top1, types, num_hard_all = [], [], [], []
    for batch in loader:
        batch = query_utils.cuda(batch, device=device)
        pred = model(graph, batch["query"], symbolic_traversal=False)
        pred = pred[:, :num_semantic]                       # drop mediator columns
        easy, hard = batch["easy_answer"], batch["hard_answer"]
        top1.append(pred.argmax(dim=-1).cpu())
        ranking, _ = query_utils.batch_evaluate(pred.clone(), (batch["type"], easy, hard))
        ranks.append(ranking.cpu())
        num_hard_all.append(hard.sum(dim=-1).cpu())
        types.extend([int(x) for x in batch["type"].cpu()])
    r = torch.cat(ranks).float() if ranks else torch.tensor([])
    return r, (torch.cat(top1) if top1 else torch.tensor([])), types, (torch.cat(num_hard_all) if num_hard_all else torch.tensor([]))


def metrics(r, num_hard):
    """Query-level means (each query weighted once), as in UltraQuery's evaluate()."""
    if len(r) == 0:
        return {"n": 0}
    out = {"n_answers": int(len(r)), "n_queries": int(len(num_hard))}
    idx = torch.repeat_interleave(torch.arange(len(num_hard)), num_hard.long())
    for name, sc in (("mrr", 1.0 / r), ("hits@1", (r <= 1).float()),
                     ("hits@3", (r <= 3).float()), ("hits@10", (r <= 10).float())):
        per_q = torch.zeros(len(num_hard)).index_add_(0, idx, sc) / num_hard.clamp(min=1)
        out[name] = float(per_q[num_hard > 0].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "query-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultraquery.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-per-type", type=int, default=400)
    ap.add_argument("--views", default="original,T2_reified,FLOOR_deleted,FLOOR_noise")
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")

    ds = datasets_query.FB15k237LogicalQuery(root=args.root)
    graph = ds.test_graph
    num_base = int(graph.num_relations) // 2
    ns = graph.num_nodes
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(num_base, generator=g)
    folds = [set(perm[i::args.folds].tolist()) for i in range(args.folds)]
    keep = folds[args.fold]
    pool = set(range(num_base)) - keep
    items, per_type = select(ds, keep, ds.id2type, args.max_per_type)
    print(f"[fold {args.fold}/{args.folds}] keep {len(keep)} relations, rewrite {len(pool)}; "
          f"{len(items)} queries: {per_type}", flush=True)
    if not items:
        print("no queries in this fold"); return

    model = build_model(args.ckpt, device)
    builders = {"original": lambda d: (d.clone(), {}),
                "T2_reified": lambda d: QR.reify(d, pool, args.seed, ns),
                "FLOOR_deleted": lambda d: QR.delete(d, pool, args.seed, ns),
                "FLOOR_noise": lambda d: QR.matched_noise(d, pool, args.seed, ns)}
    records, base_top1 = {}, None
    for name in args.views.split(","):
        t0 = time.time()
        view, stats = builders[name](graph)
        view = build_relation_graph(view).to(device)
        r, t1, types, nh = score(model, view, items, device, args.batch_size, ns)
        m = metrics(r, nh); m["seconds"] = round(time.time() - t0, 1); m.update(stats)
        if name == "original":
            base_top1 = t1
        elif base_top1 is not None and len(t1) == len(base_top1):
            m["evc"] = float((t1 == base_top1).float().mean())
        # per query type
        by = {}
        if len(types) == len(t1):
            for ty in sorted(set(types)):
                idx = [i for i, x in enumerate(types) if x == ty]
                by[ds.id2type[ty]] = {"n": len(idx),
                                      "evc": (float((t1[idx] == base_top1[idx]).float().mean())
                                              if base_top1 is not None and name != "original" else None)}
        m["by_type"] = by
        records[name] = m
        print(f"  [{name:<14}] MRR {m.get('mrr', float('nan')):.4f} H@10 {m.get('hits@10', float('nan')):.4f} "
              f"EVC {m.get('evc', float('nan')):.3f} q={m.get('n_queries')} ({m['seconds']}s)", flush=True)
        del view; torch.cuda.empty_cache()

    out = Path(args.out) / f"FB15k237LogicalQuery_schema_fold{args.fold}of{args.folds}_seed{args.seed}.json"
    out.write_text(json.dumps({"dataset": "FB15k237LogicalQuery", "fold": args.fold, "folds": args.folds,
                               "kept_relations": len(keep), "rewritten_relations": len(pool),
                               "per_type": per_type, "records": records}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
