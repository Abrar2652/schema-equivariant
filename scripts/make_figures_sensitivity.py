"""Sensitivity figure, generated from results/aggregate/eval_pooled.csv (no hand-typed numbers).

fig_sensitivity : top-1 agreement with the original view after normalization, as a function of the
                  purity threshold, one line per support threshold, one column per view, one row per graph.
House style follows the paper: Okabe-Ito palette, black edges on every mark, no titles, legend outside.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregate" / "eval_pooled.csv"
FIG = ROOT / "results" / "figures"
OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.linewidth": 0.7, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
TAUS = ["0.0", "0.5", "0.7", "0.9", "1.0"]
SUPS = ["1", "2", "3", "5"]
MARK = ["o", "s", "^", "D"]


def load():
    return list(csv.DictReader(open(AGG)))


def fig_sensitivity(rows, graphs, metric="evc", name="fig_sensitivity"):
    views = [("original", "single", "untouched graph"), ("T2", "single", "reification"),
             ("ROLESHARE", "single", "shared-role reification"), ("MIXED", "single", "mixed encodings"),
             ("depth2", "cap6", "depth 2, iterated")]
    present = [g for g in graphs if any(r["dataset"] == g[0] and r["file"].endswith("e3grid.pt") for r in rows)]
    if not present:
        return
    fig, axes = plt.subplots(len(present), len(views), figsize=(6.9, 1.45 * len(present) + 0.35),
                             sharex=True, sharey="row", squeeze=False, constrained_layout=True)
    handles = None
    for gi, (ds, glabel) in enumerate(present):
        R = [r for r in rows if r["dataset"] == ds and r["file"].endswith("e3grid.pt") and r["variant"] == "A"]
        for vi, (view, pol, vlabel) in enumerate(views):
            ax = axes[gi][vi]
            hs = []
            for si, s in enumerate(SUPS):
                ys = []
                for t in TAUS:
                    x = [r for r in R if r["view"].startswith(view + "+norm") and r["support"] == s
                         and r["purity"] == t and r["stopping_policy"] == pol]
                    ys.append(float(x[0][metric]) if x else float("nan"))
                h, = ax.plot(range(len(TAUS)), ys, marker=MARK[si], ms=4.2, lw=1.1, color=OI[si],
                             markeredgecolor="black", markeredgewidth=0.5, label=f"support $s={s}$",
                             zorder=3 + (4 - si), alpha=0.95)
                hs.append(h)
            handles = hs
            ax.axvline(3, color="0.6", lw=0.6, ls=":", zorder=1)
            ax.set_xticks(range(len(TAUS))); ax.set_xticklabels(["0", "0.5", "0.7", "0.9", "1"])
            ax.set_ylim(-0.04, 1.08)
            ax.grid(axis="y", lw=0.3, color="0.85")
            if not any(y == y for h in hs for y in h.get_ydata()):
                ax.text(0.5, 0.5, "not scored", transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color="0.35")
            if gi == 0:
                ax.text(0.5, 1.04, vlabel, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.6)
            if vi == 0:
                ax.set_ylabel(f"{glabel}\ntop-1 agreement" if metric == "evc" else f"{glabel}\nMRR", fontsize=7)
            if gi == len(present) - 1:
                ax.set_xlabel(r"purity threshold $\tau$", fontsize=7)
    fig.legend(handles, [h.get_label() for h in handles], loc="outside upper center", ncol=4, frameon=False,
               fontsize=7, handlelength=1.6)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", "graphs:", [g[0] for g in present])


if __name__ == "__main__":
    rows = load()
    fig_sensitivity(rows, [("CoDExSmall", "CoDExSmall"), ("WN18RR", "WN18RR"), ("DBpedia100k", "DBpedia100k")])
