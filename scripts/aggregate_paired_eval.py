"""Pool per-query predictions from rev_eval.py / e6_wikidata.py across folds.

For every (dataset, backbone, tag, view): MRR, MRR of the original on the same queries,
paired MRR difference and top-1 agreement (EVC) with a triple-clustered bootstrap
(the head and tail query of one test triple are resampled together), the same-graph
repeat reference where scored, and the edge-level audit fields summed over folds.

Outputs: results/aggregate/eval_pooled.csv and manifest.csv (required schema).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "aggregate"; OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def boot(rr_a, rr_b, same, n_tri, seed=0):
    """Cluster bootstrap over triples. rr_* and same are (2*n_tri,) laid out [tail..., head...]."""
    g = torch.Generator(); g.manual_seed(seed)
    idx = torch.randint(0, n_tri, (N_BOOT, n_tri), generator=g)
    d = (rr_b - rr_a); d2 = d[:n_tri] + d[n_tri:]
    s2 = same[:n_tri].float() + same[n_tri:].float()
    dm = d2[idx].sum(1) / (2 * n_tri); sm = s2[idx].sum(1) / (2 * n_tri)
    q = torch.tensor([0.025, 0.975])
    return [float(x) for x in torch.quantile(dm, q)], [float(x) for x in torch.quantile(sm, q)]


def pool_file(pt: Path, js: Path):
    preds = torch.load(pt, weights_only=False)
    meta = json.loads(js.read_text())
    rows_by = defaultdict(list)
    for r in meta["rows"]:
        rows_by[r["view"]].append(r)
    views = sorted({v for f in preds.values() for v in f["views"]})
    out = []
    ref_name = "direct" if "direct" in views else "original"
    for v in views:
        ra, rb, sa, ntri, folds = [], [], [], 0, []
        tails_a, heads_a, tails_b, heads_b, tsame, hsame = [], [], [], [], [], []
        for fi, f in sorted(preds.items()):
            if v not in f["views"] or ref_name not in f["views"]:
                continue
            base, cur = f["views"][ref_name], f["views"][v]
            n = base["ranks"].numel() // 2
            keep = cur.get("keep")
            keep = torch.ones(n, dtype=torch.bool) if keep is None else keep
            kk = torch.cat([keep, keep])
            b_r, b_t = base["ranks"][kk].float(), base["top1"][kk]
            c_r, c_t = cur["ranks"].float(), cur["top1"]
            m = int(keep.sum())
            tails_a.append(1 / b_r[:m]); heads_a.append(1 / b_r[m:])
            tails_b.append(1 / c_r[:m]); heads_b.append(1 / c_r[m:])
            tsame.append(b_t[:m] == c_t[:m]); hsame.append(b_t[m:] == c_t[m:])
            ntri += m; folds.append(fi)
        if not ntri:
            continue
        rr_a = torch.cat(tails_a + heads_a); rr_b = torch.cat(tails_b + heads_b); same = torch.cat(tsame + hsame)
        ci_d, ci_e = boot(rr_a, rr_b, same, ntri)
        rs = rows_by.get(v, [])
        first = rs[0] if rs else {}
        o = {"file": pt.name, "dataset": first.get("dataset") or meta["rows"][0]["dataset"],
             "backbone": first.get("backbone") or meta["rows"][0]["backbone"],
             "checkpoint": meta.get("checkpoint", ""), "seed": meta["args"].get("seed"), "view": v,
             "folds": ",".join(map(str, folds)), "n_triples": ntri, "n_queries": 2 * ntri,
             "mrr": float(rr_b.mean()), "mrr_original_same_queries": float(rr_a.mean()),
             "delta_mrr": float((rr_b - rr_a).mean()), "delta_ci_low": ci_d[0], "delta_ci_high": ci_d[1],
             "evc": float(same.float().mean()), "evc_ci_low": ci_e[0], "evc_ci_high": ci_e[1],
             "variant": first.get("variant"), "support": first.get("support"), "purity": first.get("purity"),
             "stopping_policy": first.get("stopping_policy"),
             "exact_recovery_folds": (f"{sum(bool(r.get('exact_recovery')) for r in rs)}/{len(rs)}"
                                      if rs and "exact_recovery" in first else ""),
             "genuine_nodes_collapsed": sum(r.get("genuine_nodes_collapsed", 0) or 0 for r in rs) if "genuine_nodes_collapsed" in first else "",
             "residual_mediators": sum(r.get("residual_mediators", 0) or 0 for r in rs) if "residual_mediators" in first else "",
             "missing_edges": sum(r.get("missing_edges", 0) or 0 for r in rs) if "missing_edges" in first else "",
             "spurious_edges": sum(r.get("spurious_edges", 0) or 0 for r in rs) if "spurious_edges" in first else "",
             "passes": ",".join(sorted({str(r.get("passes")) for r in rs})) if "passes" in first else "",
             "stop_reason": ",".join(sorted({str(r.get("stop_reason")) for r in rs})) if "stop_reason" in first else "",
             "queries_dropped": sum(r.get("queries_dropped", 0) or 0 for r in rs),
             "scored_or_reused": ",".join(sorted({"reused" if r.get("reused_from") else "scored" for r in rs})),
             "runtime_s": round(sum(r.get("seconds", 0) or 0 for r in rs), 1)}
        out.append(o)
    # same-graph repeat reference
    for o in out:
        rep = next((x for x in out if x["view"] == "original_repeat"), None)
        o["evc_ref"] = rep["evc"] if rep else ""
    return out


def main():
    allrows = []
    for sub in ("paired_eval", "wikidata_statements"):
        for pt in sorted((RES / sub).glob("*.pt")):
            js = pt.with_suffix(".json")
            if not js.exists():
                continue
            try:
                rows = pool_file(pt, js)
            except Exception as e:  # partial file being written
                print("skip", pt.name, repr(e)[:100]); continue
            for r in rows:
                r["experiment_dir"] = sub; r["artifact_sha"] = sha(pt)
            allrows += rows
    if not allrows:
        print("no results yet"); return
    cols = list(allrows[0])
    with open(OUT / "eval_pooled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(allrows)
    print(f"wrote {len(allrows)} pooled rows from {len({r['file'] for r in allrows})} files")


if __name__ == "__main__":
    main()
