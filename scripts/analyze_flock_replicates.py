"""Agreement of a stochastic model within and across views, from independent replicates.

Input: results/flock_replicates/<stem>.pt  (views -> ranks [R, 2n], top1 [R, 2n]; original has 2R).
Original replicates are split into group A (first R) and group B (last R).

Reported per view (pooled over folds):
  mrr                    mean over replicates; sd across replicates; triple-bootstrap interval
  within                 mean top-1 agreement between two different replicates of the same view
  cross                  mean top-1 agreement between an original (group A) and a view replicate
  ncd                    (within_original - cross) / within_original
  tv / tv_null / excess  per-query total-variation distance between the top-1 frequency vectors of
                         original group A and the view (R replicates each), against the same distance
                         between original groups A and B; excess = tv - tv_null, triple-bootstrap interval.
                         A finite-sample diagnostic: an excess near 0 does not prove equal distributions.
  mode_agree / null      agreement of the per-query modal top-1 answer (A vs view; A vs B)
Query-sampling uncertainty (bootstrap over test triples, head and tail kept together) and replicate
uncertainty (spread over replicate pairs) are reported separately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000


def freq_tv(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b: [R, Q] top-1 ids. Per-query TV distance between empirical top-1 distributions."""
    out = torch.zeros(a.shape[1])
    for q in range(a.shape[1]):
        ids = torch.unique(torch.cat([a[:, q], b[:, q]]))
        pa = (a[:, q].unsqueeze(1) == ids).float().mean(0)
        pb = (b[:, q].unsqueeze(1) == ids).float().mean(0)
        out[q] = 0.5 * (pa - pb).abs().sum()
    return out


def pair_agree(a, b, same_view):
    """Mean over replicate pairs of per-query agreement -> [Q]; also list of per-pair means."""
    acc, per_pair = torch.zeros(a.shape[1]), []
    k = 0
    for i in range(a.shape[0]):
        for j in range(b.shape[0]):
            if same_view and j <= i:
                continue
            e = (a[i] == b[j]).float()
            acc += e; per_pair.append(float(e.mean())); k += 1
    return acc / k, per_pair


def ci(x_per_query, n_tri, g):
    """Triple-clustered bootstrap for the mean of a per-query quantity laid out [tail..., head...] per fold-concat."""
    x2 = x_per_query[:n_tri] + x_per_query[n_tri:]
    idx = torch.randint(0, n_tri, (N_BOOT, n_tri), generator=g)
    m = x2[idx].sum(1) / (2 * n_tri)
    return [float(v) for v in torch.quantile(m, torch.tensor([0.025, 0.975]))]


def main():
    stem = sys.argv[1]
    d = torch.load(ROOT / "results" / "flock_replicates" / f"{stem}.pt", weights_only=False)
    meta = json.loads((ROOT / "results" / "flock_replicates" / f"{stem}.json").read_text())
    folds = sorted(d)
    views = [v for v in d[folds[0]]["views"] if all(v in d[f]["views"] for f in folds)]
    R = d[folds[0]]["views"][views[-1]]["top1"].shape[0] if len(views) > 1 else d[folds[0]]["views"]["original"]["top1"].shape[0] // 2

    def cat(view, key):   # concat folds keeping [tails..., heads...] layout
        tails, heads = [], []
        for f in folds:
            x = d[f]["views"][view][key]; n = x.shape[1] // 2
            tails.append(x[:, :n]); heads.append(x[:, n:])
        return torch.cat(tails + heads, dim=1)
    n_tri = sum(d[f]["views"]["original"]["top1"].shape[1] // 2 for f in folds)
    g = torch.Generator(); g.manual_seed(0)
    o_top, o_rank = cat("original", "top1"), cat("original", "ranks")
    A, B = o_top[:R], o_top[R:2 * R]
    w_o, w_o_pairs = pair_agree(A, A, True)
    tv_null = freq_tv(A, B)
    mode = lambda t: torch.mode(t, dim=0).values  # noqa: E731
    out = {"stem": stem, "args": meta["args"], "folds": folds, "replicates_per_view": R, "n_triples": n_tri,
           "n_queries": 2 * n_tri, "views": {}}
    for v in views:
        top, rank = cat(v, "top1"), cat(v, "ranks")
        if v == "original":
            top_v, rank_v = B, o_rank[R:2 * R]
        else:
            top_v, rank_v = top[:R], rank[:R]
        rr = 1 / rank_v.float()
        mrr_rep = rr.mean(1)
        within, within_pairs = pair_agree(top_v, top_v, True)
        cross, cross_pairs = pair_agree(A, top_v, False)
        tv = freq_tv(A, top_v)
        ex = tv - tv_null
        ma = (mode(A) == mode(top_v)).float()
        res = {"mrr_mean": float(mrr_rep.mean()), "mrr_sd_replicates": float(mrr_rep.std()),
               "mrr_ci_triples": ci(rr.mean(0), n_tri, g),
               "within": float(within.mean()), "within_ci_triples": ci(within, n_tri, g),
               "within_sd_pairs": float(torch.tensor(within_pairs).std()),
               "cross_vs_originalA": float(cross.mean()), "cross_ci_triples": ci(cross, n_tri, g),
               "cross_sd_pairs": float(torch.tensor(cross_pairs).std()),
               "within_originalA": float(w_o.mean()),
               "ncd": float((w_o.mean() - cross.mean()) / w_o.mean()),
               "cross_minus_within_original": float((cross - w_o).mean()),
               "cross_minus_within_original_ci": ci(cross - w_o, n_tri, g),
               "tv": float(tv.mean()), "tv_null_AB": float(tv_null.mean()),
               "excess_tv": float(ex.mean()), "excess_tv_ci_triples": ci(ex, n_tri, g),
               "mode_agreement_with_A": float(ma.mean()), "mode_agreement_ci": ci(ma, n_tri, g)}
        for k in ("exact_recovery", "residual_mediators"):
            vals = [meta["folds"][str(f)]["views"].get(v, {}).get(k) for f in folds]
            if any(x is not None for x in vals):
                res[k] = vals
        out["views"]["original_groupB" if v == "original" else v] = res
    (ROOT / "results" / "flock_replicates" / f"{stem}_analysis.json").write_text(json.dumps(out, indent=1))
    for v, r in out["views"].items():
        print(f"{v:<16} MRR {r['mrr_mean']:.4f}±{r['mrr_sd_replicates']:.4f}  within {r['within']:.3f}  cross {r['cross_vs_originalA']:.3f} "
              f"[{r['cross_ci_triples'][0]:.3f},{r['cross_ci_triples'][1]:.3f}]  NCD {r['ncd']:+.3f}  excessTV {r['excess_tv']:+.3f} "
              f"[{r['excess_tv_ci_triples'][0]:+.3f},{r['excess_tv_ci_triples'][1]:+.3f}]  mode {r['mode_agreement_with_A']:.3f}")


if __name__ == "__main__":
    main()
