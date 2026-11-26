"""Descriptive analysis of the ConceptNet100k exception from paired per-query predictions.

Input: results/paired_eval/ConceptNet100k_ultra_n1200_seed0_e5.{pt,json} (original, deleted,
noise, T2 [+ normalized], MIXED). Output: results/conceptnet_strata/conceptnet_strata.json and .csv.

For each stratum (query relation, direction, anchor degree, answer degree, relation frequency)
reports n, MRR per view, paired difference to the original with a triple-clustered bootstrap
interval, top-1 agreement, and the stratum's contribution to the overall MRR change
(sum of per-query differences in the stratum divided by the total number of queries).
No mechanism is inferred here.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party" / "ultra"))
from experiments.exp01_brittleness import load_source_kg  # noqa: E402

DS = sys.argv[1] if len(sys.argv) > 1 else "ConceptNet100k"
STEM = sys.argv[2] if len(sys.argv) > 2 else f"{DS}_ultra_n1200_seed0_e5"
VIEWS = ["deleted", "noise", "T2", "MIXED"]
N_BOOT = 2000


def main():
    preds = torch.load(ROOT / "results" / "paired_eval" / f"{STEM}.pt", weights_only=False)
    kg, eval_triples, _ = load_source_kg(DS, str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    deg = torch.bincount(torch.cat([kg.triples[:, 0], kg.triples[:, 2]]), minlength=kg.num_nodes)
    rel_freq = torch.bincount(kg.triples[:, 1], minlength=kg.num_relations)
    test_freq = torch.bincount(eval_triples[:, 1], minlength=kg.num_relations)
    # one record per directional query
    rec = defaultdict(list)
    for fi, f in sorted(preds.items()):
        q = f["queries_src"]; n = len(q)
        base = f["views"]["original"]
        for d, off in (("tail", 0), ("head", n)):
            anchor = q[:, 0] if d == "tail" else q[:, 2]
            answer = q[:, 2] if d == "tail" else q[:, 0]
            rec["fold"] += [fi] * n; rec["triple"] += [f"{fi}:{i}" for i in range(n)]
            rec["relation"] += q[:, 1].tolist(); rec["direction"] += [d] * n
            rec["anchor_deg"] += deg[anchor].tolist(); rec["answer_deg"] += deg[answer].tolist()
            rec["rr_original"] += (1 / base["ranks"][off:off + n].float()).tolist()
            rec["top1_original"] += base["top1"][off:off + n].tolist()
            for v in VIEWS:
                if v in f["views"]:
                    rec[f"rr_{v}"] += (1 / f["views"][v]["ranks"][off:off + n].float()).tolist()
                    rec[f"top1_{v}"] += f["views"][v]["top1"][off:off + n].tolist()
    N = len(rec["fold"])
    views = [v for v in VIEWS if f"rr_{v}" in rec and len(rec[f"rr_{v}"]) == N]
    T = {k: torch.tensor(v) if not isinstance(v[0], str) else v for k, v in rec.items()}
    tri_ids = {t: i for i, t in enumerate(sorted(set(rec["triple"])))}
    tri = torch.tensor([tri_ids[t] for t in rec["triple"]])
    g = torch.Generator(); g.manual_seed(0)

    def bins(x, edges, names):
        out = []
        for v in x.tolist():
            for e, nm in zip(edges, names):
                if v <= e:
                    out.append(nm); break
            else:
                out.append(names[-1])
        return out

    strata = {
        "all": ["all"] * N,
        "direction": rec["direction"],
        "relation": [f"r{r}" for r in rec["relation"]],
        "relation_x_direction": [f"r{r}:{d}" for r, d in zip(rec["relation"], rec["direction"])],
        "anchor_degree": bins(T["anchor_deg"], [1, 3, 10, 30], ["1", "2-3", "4-10", "11-30", ">30"]),
        "answer_degree": bins(T["answer_deg"], [1, 3, 10, 30], ["1", "2-3", "4-10", "11-30", ">30"]),
        "relation_train_frequency": bins(rel_freq[T["relation"]], [1000, 3000, 10000], ["<=1k", "1k-3k", "3k-10k", ">10k"]),
    }
    rows = []
    for sname, lab in strata.items():
        for val in sorted(set(lab)):
            m = torch.tensor([x == val for x in lab])
            n = int(m.sum())
            if n < 20 and sname != "all":
                continue
            row = {"stratum": sname, "value": val, "n_queries": n, "share_of_queries": n / N,
                   "mrr_original": float(T["rr_original"][m].mean())}
            # cluster bootstrap over triples that have a query in this stratum
            ids = tri[m]; uniq, inv = torch.unique(ids, return_inverse=True)
            for v in views:
                d = (T[f"rr_{v}"] - T["rr_original"])[m]
                same = (T[f"top1_{v}"] == T["top1_original"])[m].float()
                dsum = torch.zeros(len(uniq)).index_add_(0, inv, d)
                cnt = torch.zeros(len(uniq)).index_add_(0, inv, torch.ones(n))
                idx = torch.randint(0, len(uniq), (N_BOOT, len(uniq)), generator=g)
                bm = dsum[idx].sum(1) / cnt[idx].sum(1)
                lo, hi = torch.quantile(bm, torch.tensor([0.025, 0.975])).tolist()
                row.update({f"mrr_{v}": float(T[f"rr_{v}"][m].mean()), f"delta_{v}": float(d.mean()),
                            f"delta_{v}_ci": [lo, hi], f"evc_{v}": float(same.mean()),
                            f"contribution_{v}": float(d.sum()) / N,
                            f"frac_improved_{v}": float((d > 0).float().mean()),
                            f"frac_worse_{v}": float((d < 0).float().mean())})
            rows.append(row)
    out = ROOT / "results" / "conceptnet_strata"; out.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": DS, "artifact": STEM, "n_queries": N, "views": views,
            "relations_in_graph": int(kg.num_relations), "test_triples": int(len(eval_triples)),
            "test_relation_counts": {f"r{i}": int(c) for i, c in enumerate(test_freq.tolist()) if c},
            "train_relation_counts": {f"r{i}": int(c) for i, c in enumerate(rel_freq.tolist())}}
    (out / f"{DS}_strata.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    with open(out / f"{DS}_strata.csv", "w", newline="") as f:
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("stratum", "value", "n_queries"), k))
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["stratum"] in ("all", "direction", "anchor_degree", "answer_degree", "relation_train_frequency") or \
                (r["stratum"] == "relation" and abs(r.get("contribution_T2", 0)) > 0.004):
            print(f"{r['stratum']:<26}{r['value']:<10} n={r['n_queries']:<5} orig {r['mrr_original']:.3f} "
                  + " ".join(f"{v}: {r[f'mrr_{v}']:.3f} (d {r[f'delta_{v}']:+.3f} [{r[f'delta_{v}_ci'][0]:+.3f},{r[f'delta_{v}_ci'][1]:+.3f}], contrib {r[f'contribution_{v}']:+.4f}, evc {r[f'evc_{v}']:.2f})"
                             for v in views if v in ("T2", "deleted")))


if __name__ == "__main__":
    main()
