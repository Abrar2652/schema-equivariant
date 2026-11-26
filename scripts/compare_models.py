"""Head-to-head model table on identical queries, with each model's own EVC null.

ULTRA is deterministic (null EVC 1.000, established by the C0 renaming control);
FLOCK is stochastic (null = EVC of the original view re-scored at another sampling
seed). Comparing raw EVC across them is meaningless, so this reports the
normalised consistency deficit alongside.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.consistency import normalised_consistency_deficit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultra", required=True)
    ap.add_argument("--flock", required=True)
    args = ap.parse_args()
    u = json.loads(Path(args.ultra).read_text())
    f = json.loads(Path(args.flock).read_text())
    up, fp = u["pooled"], f["pooled"]
    u_null = up["C0_renaming"]["evc"]          # deterministic: must be 1.000
    f_null = f.get("stochastic_floor_evc") or fp["original_reseeded"]["evc"]

    print(f"identical queries: ULTRA n={up['original']['n']}, FLOCK n={fp['original']['n']}")
    print(f"EVC null: ULTRA {u_null:.3f} (C0 control)   FLOCK {f_null:.3f} (reseeded original)\n")
    print(f"| {'view':<16} | {'ULTRA MRR':>9} | {'drop':>7} | {'EVC':>6} | {'NCD':>5} "
          f"|| {'FLOCK MRR':>9} | {'drop':>7} | {'EVC':>6} | {'NCD':>5} |")
    print(f"|{'-'*18}|{'-'*11}|{'-'*9}|{'-'*8}|{'-'*7}||{'-'*11}|{'-'*9}|{'-'*8}|{'-'*7}|")
    for v in ["original", "C0_renaming", "C1_inversion", "FLOOR_deleted",
              "FLOOR_noise", "T2_reified"]:
        um, fm = up.get(v), fp.get(v)
        if not um or not fm:
            continue
        un = normalised_consistency_deficit(um.get("evc", u_null), u_null)
        fn = normalised_consistency_deficit(fm.get("evc", f_null), f_null)
        print(f"| {v:<16} | {um['mrr']:>9.4f} | {um.get('rel_drop_pct', 0):>+6.1f}% "
              f"| {um.get('evc', float('nan')):>6.3f} | {un:>5.2f} "
              f"|| {fm['mrr']:>9.4f} | {fm.get('rel_drop_pct', 0):>+6.1f}% "
              f"| {fm.get('evc', float('nan')):>6.3f} | {fn:>5.2f} |")

    ur, fr = up.get("T2_reified", {}), fp.get("T2_reified", {})
    ud, fd = up.get("FLOOR_deleted", {}), fp.get("FLOOR_deleted", {})
    un_, fn_ = up.get("FLOOR_noise", {}), fp.get("FLOOR_noise", {})
    def rec(view, deleted, noise):
        if not (view and deleted and noise) or deleted["mrr"] <= noise["mrr"]:
            return float("nan")
        return (view["mrr"] - noise["mrr"]) / (deleted["mrr"] - noise["mrr"])
    print(f"\nrecovery from matched noise back toward a clean graph: "
          f"ULTRA {rec(ur, ud, un_):.2f}   FLOCK {rec(fr, fd, fn_):.2f}")
    def scr(orig, view, deleted):
        d = orig["mrr"] - deleted["mrr"]
        return (orig["mrr"] - view["mrr"]) / d if d > 0 else float("nan")
    print(f"schema cost ratio (>1 = worse than deleting the facts): "
          f"ULTRA {scr(up['original'], ur, ud):.2f}   FLOCK {scr(fp['original'], fr, fd):.2f}")


if __name__ == "__main__":
    main()
