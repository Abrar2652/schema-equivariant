"""Experiment 12 -- what does canonicalization cost when the graph was never rewritten?

Experiment 7 credits the structural normaliser with recovering a uniform
reification essentially exactly. But that credit is only collectible if you *know*
the graph was rewritten. A deployed reasoner does not: it is handed a knowledge
graph and has to decide whether the mediator-shaped nodes in it are rewrite
artefacts or genuine entities.

Experiment 9 measured how often the normaliser fires on untouched graphs -- 4.0%
of WN18RR's nodes, 3.3% of DBpedia100k's. This measures what that costs in MRR,
which turns the canonicalization question into a decision problem with two error
directions:

    leave a rewritten graph alone   -> lose the schema gap  (~25% on CoDExSmall)
    canonicalize an untouched graph -> lose whatever this experiment measures

A learned method that is merely *comparable* to canonicalization is preferable if
the second cost is real, because it does not require knowing which case you are in.
If the second cost is ~zero everywhere, canonicalization is simply the right answer
and the paper has to say so.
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

from baselines.canonicalization import structural_canonicalize  # noqa: E402
from schema_shift.core.kg import KG  # noqa: E402


def random_collapse(kg, n_collapse: int, seed: int = 0):
    """Control: collapse the same number of *arbitrary* degree-2 nodes.

    ConceptNet100k's blind canonicalization does not merely damage the graph, it
    changes MRR substantially. Two explanations fit: the model genuinely prefers
    the collapsed encoding of that knowledge, or any densification that turns
    two-hop paths into direct edges would do as well. This control separates them
    by collapsing nodes chosen for their degree alone, ignoring whether their
    relation pair is used consistently anywhere else.
    """
    from collections import defaultdict
    out_edges = defaultdict(list)
    in_count = defaultdict(int)
    for h, r, t in kg.triples.tolist():
        out_edges[h].append((r, t))
        in_count[t] += 1
    cands = [n for n, o in out_edges.items() if len(o) == 2 and not in_count.get(n, 0)]
    g = torch.Generator(); g.manual_seed(seed)
    if len(cands) > n_collapse:
        idx = torch.randperm(len(cands), generator=g)[:n_collapse].tolist()
        cands = [cands[i] for i in idx]
    chosen = set(cands)
    keep_rows, recovered = [], []
    pair_rel: dict[tuple[int, int], int] = {}
    next_rel = kg.num_relations
    for h, r, t in kg.triples.tolist():
        if h in chosen:
            continue
        keep_rows.append((h, r, t))
    for n in chosen:
        (r0, t0), (r1, t1) = sorted(out_edges[n])
        key = (r0, r1)
        if key not in pair_rel:
            pair_rel[key] = next_rel; next_rel += 1
        recovered.append((t0, pair_rel[key], t1))
    rows = keep_rows + recovered
    tri = torch.tensor(rows, dtype=torch.long) if rows else torch.zeros((0, 3), dtype=torch.long)
    used = sorted({int(r) for r in tri[:, 1].tolist()})
    remap = {r: i for i, r in enumerate(used)}
    lut = torch.zeros(next_rel, dtype=torch.long)
    for a, b in remap.items():
        lut[a] = b
    tri = torch.stack([tri[:, 0], lut[tri[:, 1]], tri[:, 2]], dim=1)
    out = KG(triples=tri, num_nodes=kg.num_nodes, num_relations=len(used),
             num_semantic_nodes=kg.num_semantic_nodes,
             relation_names=[f"rc_{i}" for i in range(len(used))],
             name=f"{kg.name}+randomcollapse")
    kept_map = {int(r): remap[int(r)] for r in range(kg.num_relations) if int(r) in remap}
    return out, {"collapsed_nodes": len(chosen), "kept_relation_map": kept_map}
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from metrics.consistency import equivalent_view_consistency, paired_bootstrap_ci  # noqa: E402
from schema_shift.adapters.ultra_adapter import (  # noqa: E402
    FilterIndex, kg_to_ultra_data, ranking_metrics, score_view,
)


def edges_damaged(src_kg, canon_kg, remap) -> float:
    """Fraction of a kept relation's edges that the normaliser removed.

    Collapsing a mediator deletes the two edges attached to it, and those edges
    belong to relations the normaliser intended to keep. This is the real damage
    figure -- distinct from how many nodes it merged.
    """
    old_n, new_n = {}, {}
    for _h, r, _t in src_kg.triples.tolist():
        old_n[r] = old_n.get(r, 0) + 1
    for _h, r, _t in canon_kg.triples.tolist():
        new_n[r] = new_n.get(r, 0) + 1
    lost = sum(max(old_n.get(o, 0) - new_n.get(n, 0), 0) for o, n in remap.items())
    total = sum(old_n.get(o, 0) for o in remap)
    return lost / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CoDExSmall,ConceptNet100k,WN18RR,DBpedia100k,AristoV4")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=2000)
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--purity", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    model = build_model(args.ckpt, device)
    rows = {}
    print(f"{'dataset':<16} {'orig MRR':>9}   canon=MRR(delta)/EVC   "
          f"randomcollapse=MRR(delta)/EVC")
    for name in args.datasets.split(","):
        t0 = time.time()
        try:
            kg, eval_triples, filter_triples = load_source_kg(name, args.root)
        except Exception as e:
            print(f"{name:<16} skipped: {type(e).__name__}"); continue
        sel = eval_triples
        if args.max_eval and len(sel) > args.max_eval:
            g = torch.Generator(); g.manual_seed(args.seed)
            sel = sel[torch.randperm(len(sel), generator=g)[:args.max_eval]]

        base = score_view(model, kg_to_ultra_data(kg, sel), sel, sel,
                          FilterIndex(filter_triples), kg.num_semantic_nodes,
                          device, args.batch_size)
        base_r = torch.cat([base["sem_tail_rank"], base["sem_head_rank"]])
        base_t1 = torch.cat([base["sem_tail_top1"], base["sem_head_top1"]])

        variants = {}
        canon, rep = structural_canonicalize(kg, min_support=args.min_support, purity=args.purity)
        variants["canon"] = (canon, rep)
        # control: collapse the same number of degree-2 nodes chosen at random,
        # ignoring whether their relation pair is used consistently anywhere else
        if rep["collapsed_nodes"]:
            variants["randomcollapse"] = random_collapse(
                kg, rep["collapsed_nodes"], seed=args.seed)
        remap = rep["kept_relation_map"]
        damaged = edges_damaged(kg, canon, remap)
        keep = torch.tensor([int(r) in remap for r in sel[:, 1]])
        csel = sel[keep].clone()
        if len(csel):
            csel[:, 1] = torch.tensor([remap[int(r)] for r in csel[:, 1]])
        fkeep = torch.tensor([int(r) in remap for r in filter_triples[:, 1]])
        cfilt = filter_triples[fkeep].clone()
        if len(cfilt):
            cfilt[:, 1] = torch.tensor([remap[int(r)] for r in cfilt[:, 1]])

        if len(csel) == 0:
            print(f"{name:<16} canonicalization destroyed every query relation")
            rows[name] = {"eval_kept": 0, **rep}
            continue
        kk = torch.cat([keep, keep])
        bm = ranking_metrics(base_r[kk])
        row = {"original_mrr": bm["mrr"], "eval_kept": int(keep.sum()),
               "eval_total": int(len(sel)),
               "collapsed_nodes": rep["collapsed_nodes"],
               "recovered_edges": rep["recovered_edges"],
               "frac_edges_damaged": damaged}
        line = f"{name:<16} {bm['mrr']:>9.4f}"
        for vname, (vkg, vrep) in variants.items():
            vmap = vrep["kept_relation_map"]
            vkeep = torch.tensor([int(r) in vmap for r in sel[:, 1]])
            vsel = sel[vkeep].clone()
            if not len(vsel):
                continue
            vsel[:, 1] = torch.tensor([vmap[int(r)] for r in vsel[:, 1]])
            vfk = torch.tensor([int(r) in vmap for r in filter_triples[:, 1]])
            vfl = filter_triples[vfk].clone()
            vfl[:, 1] = torch.tensor([vmap[int(r)] for r in vfl[:, 1]])
            vv = score_view(model, kg_to_ultra_data(vkg, vsel), vsel, vsel,
                            FilterIndex(vfl), vkg.num_semantic_nodes, device,
                            args.batch_size)
            v_r = torch.cat([vv["sem_tail_rank"], vv["sem_head_rank"]])
            v_t1 = torch.cat([vv["sem_tail_top1"], vv["sem_head_top1"]])
            vkk = torch.cat([vkeep, vkeep])
            ci = paired_bootstrap_ci(base_r[vkk], v_r, seed=args.seed)
            row[vname] = {"mrr": ranking_metrics(v_r)["mrr"],
                          "delta_mrr": ci["delta_mrr"], "ci_low": ci["ci_low"],
                          "ci_high": ci["ci_high"],
                          "evc": equivalent_view_consistency(base_t1[vkk], v_t1),
                          "collapsed_nodes": vrep["collapsed_nodes"]}
            line += (f"  {vname}={row[vname]['mrr']:.4f}"
                     f"({ci['delta_mrr']:+.4f})/EVC{row[vname]['evc']:.2f}")
        row["seconds"] = round(time.time() - t0, 1)
        rows[name] = row
        print(line + f"  dmg {100*damaged:.2f}%", flush=True)

    ptag = f"_purity{args.purity:g}" if args.purity > 0 else ""
    out = Path(args.out) / f"blind_canonicalization{ptag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    print("\nA negative delta is the price of canonicalizing a graph that was never")
    print("rewritten -- the error a deployed normaliser makes when it cannot tell.")


if __name__ == "__main__":
    main()
