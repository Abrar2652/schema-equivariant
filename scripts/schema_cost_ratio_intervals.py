"""Schema cost ratio SCR = (MRR_orig - MRR_T2) / (MRR_orig - MRR_deleted) with triple-clustered
bootstrap intervals, from the paired-evaluation runs that kept per-query ranks (tags scr, e1c_scr).
Ranks are laid out [tails..., heads...] per fold; the two directions of a test triple are resampled together.
Writes results/reporting/scr_intervals.json.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "results" / "paired_eval"
N_BOOT = 5000


def per_triple(d, view):
    out = []
    for f in sorted(d):
        r = 1 / d[f]["views"][view]["ranks"].float(); n = r.numel() // 2
        out.append(r[:n] + r[n:])
    return torch.cat(out) / 2


def scr(o, t, dl):
    return float((o.mean() - t.mean()) / (o.mean() - dl.mean()))


def boot(o, t, dl, g):
    n = o.numel(); idx = torch.randint(0, n, (N_BOOT, n), generator=g)
    O, T, D = o[idx].mean(1), t[idx].mean(1), dl[idx].mean(1)
    den = O - D
    q = torch.quantile((O - T) / den, torch.tensor([0.025, 0.975]))
    dq = torch.quantile(den, torch.tensor([0.025, 0.975]))
    return [float(x) for x in q], [float(x) for x in dq], float((den <= 0).float().mean())


def main():
    res = {}
    g = torch.Generator(); g.manual_seed(0)
    groups = {}
    for p in sorted(set(EV.glob("*_scr.pt"))):
        ds = p.name.split("_")[0]
        d = torch.load(p, weights_only=False)
        if not all(v in d[f]["views"] for f in d for v in ("original", "deleted", "T2")) or len(d) < 5:
            print("skip (incomplete)", p.name); continue
        o, t, dl = (per_triple(d, v) for v in ("original", "T2", "deleted"))
        groups.setdefault(ds, []).append((o, t, dl))
        g = torch.Generator(); g.manual_seed(0)  # one generator per run: intervals do not depend on file order
        ci, dci, pneg = boot(o, t, dl, g)
        res[p.stem] = {"n_triples": o.numel(), "mrr_original": float(o.mean()), "mrr_T2": float(t.mean()),
                       "mrr_deleted": float(dl.mean()), "deletion_loss": float(o.mean() - dl.mean()),
                       "deletion_loss_ci": dci, "scr": scr(o, t, dl), "scr_ci": ci, "frac_boot_nonpositive_denominator": pneg}
    (ROOT / "results" / "reporting" / "scr_intervals.json").write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(f"{k:<44} n={r['n_triples']:>5} orig {r['mrr_original']:.4f} T2 {r['mrr_T2']:.4f} del {r['mrr_deleted']:.4f}  "
              f"SCR {r['scr']:.3f} [{r['scr_ci'][0]:.3f}, {r['scr_ci'][1]:.3f}]  delloss CI [{r['deletion_loss_ci'][0]:.4f},{r['deletion_loss_ci'][1]:.4f}]")


if __name__ == "__main__":
    main()
