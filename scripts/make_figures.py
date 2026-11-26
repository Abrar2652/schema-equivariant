"""Figures for the paper, regenerated from results/metrics/*.json. No number is typed by hand."""
import json, glob, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
M, F = ROOT / "results" / "metrics", ROOT / "results" / "figures"
F.mkdir(exist_ok=True)
# --- shared style -----------------------------------------------------------
# Okabe-Ito: the standard color-blind-safe qualitative palette. Every mark gets a
# thin black edge so the figures survive greyscale printing and low-zoom reading,
# and legends are placed outside the data area rather than over it.
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
CYCLE = [OI["blue"], OI["vermillion"], OI["green"], OI["orange"], OI["purple"], OI["sky"]]
EDGE = dict(edgecolor="black", linewidth=0.4)
plt.rcParams.update({
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.prop_cycle": plt.cycler(color=CYCLE),
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.handletextpad": 0.5, "legend.columnspacing": 1.0, "legend.borderpad": 0.2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def _outside_legend(fig, ax, ncol, y=1.02, fontsize=6.2):
    """One row of keys above the axes, clear of every mark."""
    h, l = ax.get_legend_handles_labels()
    leg = fig.legend(h, l, fontsize=fontsize, frameon=False, ncol=ncol,
                     loc="lower center", bbox_to_anchor=(0.5, y))
    return leg


def largest_run(ds):
    best, bn = None, -1
    for f in M.glob(f"{ds}_kfold5_ultra_3g_n*_seed0.json"):
        n = int(re.search(r"_n(\d+)_", f.name).group(1))
        if n > bn:
            best, bn = f, n
    return best


def _panel(ax, letter, note=None, loc="left"):
    """A small identifier inside the axes. Figures carry no titles: the caption
    names the panels and states the message. Headroom is added first so the label
    never lands on a mark."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.16 * (hi - lo))
    txt = f"({letter})" + (f" {note}" if note else "")
    x, ha = (0.02, "left") if loc == "left" else (0.98, "right")
    ax.text(x, 0.97, txt, transform=ax.transAxes, fontsize=6.4, va="top", ha=ha)


def fig_diagnosis():
    dss = ["CoDExSmall", "DBpedia100k", "WN18RR", "AristoV4", "Hetionet", "ConceptNet100k"]
    views = [("C1_inversion", "inversion $T_1$"), ("T2_reified", "reification $T_2$"),
             ("FLOOR_deleted", "floor: deleted"), ("FLOOR_noise", "floor: matched noise")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3))
    w = 0.2
    for j, (ax, key, ylabel) in enumerate([(axes[0], "mrr", "MRR relative to original"), (axes[1], "evc", "EVC (top-1 agreement)")]):
        for vi, (v, lab) in enumerate(views):
            xs, ys = [], []
            for di, ds in enumerate(dss):
                f = largest_run(ds)
                if not f:
                    continue
                p = json.loads(f.read_text())["pooled"]
                if v not in p:
                    continue
                y = p[v]["mrr"] / p["original"]["mrr"] if key == "mrr" else p[v]["evc"]
                xs.append(di + (vi - 1.5) * w); ys.append(y)
            ax.bar(xs, ys, width=w, label=lab, **EDGE)
        ax.axhline(1.0, color="k", lw=0.6, ls="--")
        ax.set_xticks(range(len(dss))); ax.set_xticklabels([d.replace("100k", "") for d in dss], rotation=20)
        ax.set_ylabel(ylabel)
        if key != "mrr":
            ax.set_ylim(0, 1.05)
    _outside_legend(fig, axes[0], 4)
    fig.tight_layout(); fig.savefig(F / "fig_diagnosis.pdf"); fig.savefig(F / "fig_diagnosis.png", dpi=160); plt.close(fig)

def _rec(f):
    return json.loads(f.read_text())["records"]

def fig_composition():
    panels = [("CoDExSmall", "CoDExSmall_composition_fold1_seed0.json", "CoDExSmall_composition_fold1_seed0_canononly_purity0.9.json", 3),
              ("DBpedia100k", "DBpedia100k_composition_fold1_seed0_aug.json", "DBpedia100k_composition_fold1_seed0_canononly_purity0.9.json", 2),
              ("WN18RR", "WN18RR_composition_fold1_seed0_canononly_yield0.05.json", "WN18RR_composition_fold1_seed0_canononly_purity0.9.json", 3)]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4, 2.2), sharey=False)
    style = {"zeroshot": ("zero-shot", OI["black"], "o"), "aug": ("augmentation", OI["blue"], "s"),
             "canon x1 (zero-shot)": ("normalizer, one pass", OI["orange"], "^"),
             "canon fixed-pt (zero-shot)": ("fixed point, support only", OI["vermillion"], "v"),
             "canon fixed-pt/purity0.9 (zero-shot)": ("fixed point + purity", OI["green"], "D")}
    for ax, (ds, main, pur, maxd) in zip(axes, panels):
        recs = {}
        for fn in (main, pur):
            f = M / fn
            if f.exists():
                for m, row in _rec(f).items():
                    recs.setdefault(m, row)
        for m, (lab, c, mk) in style.items():
            if m not in recs:
                continue
            row = recs[m]; xs, ys = [], []
            if isinstance(row.get("original"), float):
                xs.append(0); ys.append(row["original"])
            for d in range(1, maxd + 1):
                v = row.get(f"depth{d}")
                if v:
                    xs.append(d); ys.append(v["mrr"])
            ax.plot(xs, ys, marker=mk, color=c, label=lab, ms=4, lw=1.1,
                    markeredgecolor="black", markeredgewidth=0.4)
        orig = recs["zeroshot"]["original"]
        ax.axhline(orig, color="k", lw=0.5, ls=":")
        _panel(ax, "abc"[list(dict.fromkeys([p[0] for p in panels])).index(ds)], ds)
        ax.set_xlabel("composition depth $d$"); ax.set_xticks(range(0, maxd + 1))
    axes[0].set_ylabel("MRR")
    handles, labels = {}, []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h; labels.append(l)
    fig.legend([handles[l] for l in labels], labels, fontsize=6.5, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(F / "fig_composition.pdf"); fig.savefig(F / "fig_composition.png", dpi=160); plt.close(fig)

def fig_flock():
    import sys; sys.path.insert(0, str(ROOT))
    from metrics.consistency import normalised_consistency_deficit as ncd
    pairs = []
    for ff in sorted(M.glob("*_flock_kfold5_n16_seed*.json")):
        ds, seed = ff.name.split("_flock_kfold5_n16_seed")[0], ff.name.rsplit("seed", 1)[1].replace(".json", "")
        for n in (80, 150):
            uf = M / f"{ds}_kfold5_ultra_3g_n{n}_seed{seed}.json"
            if uf.exists():
                pairs.append((f"{ds.replace('100k','')} s{seed}", uf, ff)); break
    fig, ax = plt.subplots(figsize=(6.4, 2.0))
    w = 0.38
    for i, (lab, uf, ff) in enumerate(pairs):
        up = json.loads(uf.read_text())["pooled"]; fd = json.loads(ff.read_text()); fp = fd["pooled"]
        un = up["C0_renaming"]["evc"]; fn = fd.get("stochastic_floor_evc") or fp["original_reseeded"]["evc"]
        u, f = ncd(up["T2_reified"]["evc"], un), ncd(fp["T2_reified"]["evc"], fn)
        ax.bar(i - w / 2, u, w, color=OI["vermillion"], label="ULTRA (message passing)" if i == 0 else None, **EDGE)
        ax.bar(i + w / 2, max(f, 0), w, color=OI["green"], label="FLOCK (anonymized walks)" if i == 0 else None, **EDGE)
        ax.text(i + w / 2, max(f, 0) + 0.02, f"{f:.2f}", ha="center", fontsize=6)
        ax.text(i - w / 2, u + 0.02, f"{u:.2f}", ha="center", fontsize=6)
    # FLOCK at its published 128-walk budget (two DBpedia100k folds), hatched
    fb = M / "DBpedia100k_flock_kfold5_n128_folds0-1_v4_seed0.json"
    ub = M / "DBpedia100k_kfold5_ultra_3g_n80_seed0.json"
    if not ub.exists():
        ub = M / "DBpedia100k_kfold5_ultra_3g_n150_seed0.json"
    if fb.exists() and ub.exists():
        i = len(pairs)
        up = json.loads(ub.read_text())["pooled"]; fd = json.loads(fb.read_text()); fp = fd["pooled"]
        u = ncd(up["T2_reified"]["evc"], up["C0_renaming"]["evc"])
        f = ncd(fp["T2_reified"]["evc"], fp["original_reseeded"]["evc"])
        ax.bar(i - w / 2, u, w, color=OI["vermillion"], **EDGE)
        ax.bar(i + w / 2, max(f, 0), w, color=OI["green"], hatch="////", **EDGE)
        ax.text(i + w / 2, max(f, 0) + 0.02, f"{f:.2f}", ha="center", fontsize=6)
        ax.text(i - w / 2, u + 0.02, f"{u:.2f}", ha="center", fontsize=6)
        pairs.append(("DBpedia s0\n128 walks, 2 folds", ub, fb))
    ax.set_xticks(range(len(pairs))); ax.set_xticklabels([p[0] for p in pairs], rotation=15)
    ax.set_ylabel("NCD under reification\n(fraction of achievable\nconsistency destroyed)"); ax.set_ylim(0, 1.05)
    _outside_legend(fig, ax, 2, y=1.0, fontsize=6.5)
    fig.tight_layout(); fig.savefig(F / "fig_flock.pdf"); fig.savefig(F / "fig_flock.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------------------
# Added 2026-09-09. Each of these shows something a table cannot: a shape, a
# trend across a continuum, a separation, or a mechanism.
# ---------------------------------------------------------------------------

def fig_depth_axis():
    """Two independent ways of pushing evidence away from the anchor, one axis.

    Stacking rewrites (composition depth d puts a fact 2^d hops away) and asking
    longer queries (an h-projection chain over singly-reified evidence puts it 2h
    hops away) are different experiments on different backbones. Against
    hops-to-evidence they show the same signature Thm. 4 predicts: decline until
    the evidence leaves the model's L-hop horizon, then a floor.
    """
    import glob, os, collections, statistics as st
    comp = collections.defaultdict(dict)
    for f in glob.glob(str(M / "*_composition_fold1_seed0*.json")):
        ds = os.path.basename(f).split("_composition")[0]
        zs = json.loads(Path(f).read_text())["records"].get("zeroshot")
        if not zs:
            continue
        for k, v in zs.items():
            if isinstance(v, dict) and "evc" in v and k.startswith("depth"):
                comp[ds][int(k[5:])] = v["evc"]
    qt = collections.defaultdict(list)
    for f in glob.glob(str(M / "FB15k237LogicalQuery_schema_fold*.json")):
        for t, c in (json.loads(Path(f).read_text())["records"]["T2_reified"].get("by_type") or {}).items():
            if c.get("evc") is not None:
                qt[t].append(c["evc"])
    if not comp or not qt:
        return
    fig, ax = plt.subplots(figsize=(5.5, 1.95))
    for ds, pts in sorted(comp.items()):
        xs = [1] + [2 ** d for d in sorted(pts)]
        ys = [1.0] + [pts[d] for d in sorted(pts)]
        ax.plot(xs, ys, marker="o", ms=3.6, lw=1.1, alpha=0.95,
                markeredgecolor="black", markeredgewidth=0.35,
                label=f"stacked rewrites: {ds.replace('100k', '')}")
    chain = [("1p", 2), ("2p", 4), ("3p", 6)]
    xs = [1] + [h for t, h in chain if t in qt]
    ys = [1.0] + [st.mean(qt[t]) for t, h in chain if t in qt]
    ax.plot(xs, ys, marker="s", ms=6, lw=2.2, color="black",
            markeredgecolor="black", markeredgewidth=0.4,
            label="longer queries: FB15k-237 (UltraQuery)")
    ax.axvline(6, color="0.4", ls="--", lw=0.9)
    ax.annotate("6-hop horizon", xy=(6.15, 0.93), fontsize=6.5, color="0.35", va="center")
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 6, 8]); ax.set_xticklabels(["1\n(no rewrite)", "2", "4", "6", "8"])
    ax.set_xlabel("hops from the anchor to the evidence the query needs")
    ax.set_ylabel("top-1 agreement ($\\mathrm{EVC}$)")
    ax.set_ylim(0, 1.05)
    _outside_legend(fig, ax, 3, y=1.0, fontsize=5.9)
    fig.tight_layout(); fig.savefig(F / "fig_depth_axis.pdf"); fig.savefig(F / "fig_depth_axis.png", dpi=160); plt.close(fig)


def fig_remedy_map():
    """What each remedy fixes and what it does not; every cell read from a saved run."""
    import numpy as np
    def ev(fn, key, sub="pooled"):
        f = M / fn
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        d = d.get(sub, d) if sub else d
        v = d.get(key)
        return v.get("evc") if isinstance(v, dict) else None

    def comp(fn, method, depth):
        f = M / fn
        if not f.exists():
            return None
        r = json.loads(f.read_text())["records"].get(method)
        return (r or {}).get(f"depth{depth}", {}).get("evc")

    def train(view, cfg):
        f = M / "DBpedia100k_schematrain_fold1_seed0.json"
        if not f.exists():
            return None
        return json.loads(f.read_text())["records"].get(cfg, {}).get(view, {}).get("evc")

    def safety(fn):
        f = M / fn
        return json.loads(f.read_text())["DBpedia100k"]["canon"]["evc"] if f.exists() else None

    DB_S = "DBpedia100k_canon_kfold5_2motif_seed0.json"
    DB_P = "DBpedia100k_canon_kfold5_2motif_purity0.9_seed0.json"
    DB_Q = "DBpedia100k_canon_kfold5_2motif_purity0.9_cqr_seed0.json"
    IV = "CoDExSmall_inversion_mechanism_seed0.json"
    rows = [
        ("uniform reification", [ev(DB_S, "T2_reified"), train("T2_reified_seen", "aug"), train("T2_reified_seen", "pc"),
                                 ev(DB_S, "T2_reified+canon"), ev(DB_P, "T2_reified+canon"), ev(DB_Q, "T2_reified")]),
        ("mixed schema", [ev(DB_S, "MIXED"), train("HELDOUT_mixed", "aug"), train("HELDOUT_mixed", "pc"),
                          ev(DB_S, "MIXED+canon"), ev(DB_P, "MIXED+canon"), ev(DB_Q, "MIXED")]),
        ("composition, depth 2", [comp("DBpedia100k_composition_fold1_seed0_aug.json", "zeroshot", 2),
                                  comp("DBpedia100k_composition_fold1_seed0_aug.json", "aug", 2),
                                  comp("DBpedia100k_composition_fold1_seed0_pc.json", "pc", 2),
                                  comp("DBpedia100k_composition_fold1_seed0_aug.json", "canon fixed-pt (zero-shot)", 2),
                                  comp("DBpedia100k_composition_fold1_seed0_canononly_purity0.9.json",
                                       "canon fixed-pt/purity0.9 (zero-shot)", 2), None]),
        ("untouched graph (safety)", [1.0, None, None, safety("blind_canonicalization.json"),
                                      safety("blind_canonicalization_purity0.9.json"), None]),
        ("partial motifs (50%)", [ev(DB_S, "T2_reified"), None, None,
                                    ev(DB_S, "T2_reified+canon@50"), ev(DB_P, "T2_reified+canon@50"), None]),
        ("inversion", [ev(IV, "as_shipped", sub=None), None, None, None, None,
                       ev(IV, "consistent_query_relation", sub=None)]),
    ]
    cols = ["no remedy", "augmentation", "consistency\nobjective", "normalizer\n(support only)",
            "normalizer\n+ purity", "Prop. 2\nconditioning"]
    A = np.array([[np.nan if v is None else float(v) for v in r[1]] for r in rows])
    fig, ax = plt.subplots(figsize=(5.5, 2.15))
    cmap = plt.get_cmap("RdYlBu").copy(); cmap.set_bad("0.88")  # RdYlGn is not color-blind safe
    im = ax.imshow(np.ma.masked_invalid(A), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for x in range(A.shape[1] + 1):
        ax.axvline(x - 0.5, color="black", lw=0.4)
    for y in range(A.shape[0] + 1):
        ax.axhline(y - 0.5, color="black", lw=0.4)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=6.2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isnan(A[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color="0.45")
            else:
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="black" if 0.2 < A[i, j] < 0.8 else "white")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("top-1 agreement ($\\mathrm{EVC}$)", fontsize=6.2); cb.ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(F / "fig_remedy_map.pdf"); fig.savefig(F / "fig_remedy_map.png", dpi=160); plt.close(fig)


def fig_rank_migration():
    """How far the correct answer is pushed, re-encoded versus deleted.

    Pooled MRR can be identical while the damage is distributed very differently.
    Each curve is the fraction of queries whose gold answer fell by at least a given
    factor. On CoDExSmall re-encoding and deletion cost the same MRR (schema cost
    ratio 0.98) yet re-encoding pushes nearly twice as many answers more than
    tenfold down the ranking -- a difference no summary statistic reports.
    """
    import glob, os
    import numpy as np
    files = sorted(glob.glob(str(M / "*_rankmigration_allfolds_seed0.json")))
    if not files:
        return
    style = {"C0_renaming": ("renaming (control)", OI["green"], "-"),
             "T2_reified": ("re-encoded (same facts)", OI["vermillion"], "-"),
             "FLOOR_deleted": ("deleted (facts removed)", OI["blue"], "--"),
             "FLOOR_noise": ("matched-structure noise", "0.45", ":")}
    fig, axes = plt.subplots(1, len(files), figsize=(5.5, 2.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, files):
        d = json.loads(Path(f).read_text())
        ds = os.path.basename(f).split("_rankmigration")[0]
        base = np.array(d["views"]["original"]["rank"], dtype=float)
        grid = np.logspace(0, 3, 60)
        for k, (lab, c, ls) in style.items():
            if k not in d["views"]:
                continue
            r = np.array(d["views"][k]["rank"], dtype=float)
            ratio = r / base
            frac = [(ratio >= g).mean() for g in grid]
            ax.plot(grid, frac, color=c, ls=ls, lw=1.3, label=lab)
        ax.set_xscale("log"); ax.set_xlabel("answer pushed down by at least $\\times$", fontsize=7)
        _panel(ax, "ab"[files.index(f)], f"{ds}, $n$={d['n']}", loc="right")
        ax.tick_params(labelsize=6); ax.set_ylim(0, 0.8)
        ax.axvline(10, color="0.75", lw=0.7, ls="-", zorder=0)
    axes[0].set_ylabel("fraction of queries", fontsize=7)
    _outside_legend(fig, axes[0], 4, y=1.0, fontsize=6.0)
    fig.tight_layout(); fig.savefig(F / "fig_rank_migration.pdf")
    fig.savefig(F / "fig_rank_migration.png", dpi=160); plt.close(fig)


def fig_purity_sweep():
    """Is the purity threshold a knife edge? Both error types against the threshold.

    Top: genuine nodes the normalizer destroys on an untouched graph (false
    positives). Bottom: the fraction of the rewrite's own mediators it recovers.
    A wide plateau where the first is zero and the second is one is the answer to
    "you tuned this".
    """
    f = M / "purity_sweep.json"
    if not f.exists():
        return
    rows = json.loads(f.read_text())["rows"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.5, 2.8), sharex=True)
    for ds, rs in sorted(rows.items()):
        taus = [r["tau"] for r in rs]
        a1.plot(taus, [max(r["false_positives_untouched"], 0.3) for r in rs], marker="o", ms=3.4, lw=1.1,
                markeredgecolor="black", markeredgewidth=0.35, label=ds.replace("100k", ""))
        a2.plot(taus, [r["recall"] for r in rs], marker="o", ms=3.4, lw=1.1,
                markeredgecolor="black", markeredgewidth=0.35)
    a1.set_yscale("log"); a1.set_ylabel("genuine nodes\ndestroyed", fontsize=7)
    a1.axhline(0.3, color="0.7", lw=0.6, ls=":")
    a1.annotate("zero", xy=(0.01, 0.31), fontsize=5.5, color="0.45")
    a2.set_ylabel("rewrite mediators\nrecovered", fontsize=7); a2.set_ylim(-0.03, 1.05)
    a2.set_xlabel("relation-purity threshold $\\tau$", fontsize=7)
    for ax in (a1, a2):
        ax.axvspan(0.8, 1.0, color=OI["green"], alpha=0.12, lw=0)
        ax.axvline(0.9, color=OI["green"], lw=1.1, ls="--")
        ax.tick_params(labelsize=6)
    a1.annotate("safe plateau; we use $\\tau=0.9$", xy=(0.42, 0.86), xycoords="axes fraction",
                fontsize=6.5, color=OI["green"])
    _outside_legend(fig, a1, 4, y=1.0, fontsize=6.0)
    fig.tight_layout(); fig.savefig(F / "fig_purity_sweep.pdf"); fig.savefig(F / "fig_purity_sweep.png", dpi=160)
    plt.close(fig)



def _probe_acc(ds, view_key):
    """Accuracy of the view probe from Experiment 17, if it was run for this pair."""
    f = M / f"{ds}_schema_probe_seed0.json"
    if not f.exists():
        cands = sorted(M.glob(f"{ds}*probe*.json")) or sorted(M.glob("*probe*.json"))
        if not cands:
            return None
        f = cands[0]
    d = json.loads(f.read_text())
    return d.get(f"view_probe_original_vs_{view_key}")


def fig_representation_space():
    """A picture of the disease: the model's own states separate by *how the graph
    was written*, which is exactly the factor that should have been invisible.

    Experiment 17 reports that a linear probe recovers the view at ceiling accuracy
    against a renaming null of ~0.5. The number is abstract; projecting the states
    shows the renaming control collapsing onto the original while reification and
    inversion move away.
    """
    import glob, os
    import numpy as np
    import torch
    files = sorted(glob.glob(str(M / "*_representations_fold*_seed0.pt")))
    if not files:
        return
    for f in files:
        Z = torch.load(f, map_location="cpu")
        ds = os.path.basename(f).split("_representations")[0]
        names = [k for k in ("original", "C0_renamed", "C1_inverted", "T2_reified") if k in Z]
        n = min(min(Z[k].shape[0] for k in names), 1500)
        X = torch.cat([Z[k][:n] for k in names]).float()
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        # PCA via SVD on the centerd matrix
        torch.manual_seed(0)  # pca_lowrank is randomized; seed it so the figure is reproducible
        U, S, V = torch.pca_lowrank(X, q=2)
        P = (X @ V[:, :2]).numpy()
        lab = {"C0_renamed": ("renamed (control)", OI["green"], "^"),
               "C1_inverted": ("inverted", OI["orange"], "s"),
               "T2_reified": ("reified", OI["vermillion"], "D")}
        others = [k for k in ("C0_renamed", "C1_inverted", "T2_reified") if k in names]
        fig, axes = plt.subplots(1, len(others), figsize=(5.5, 1.95), sharex=True, sharey=True)
        import numpy as _np
        axes = _np.atleast_1d(axes)
        oi = names.index("original")
        for ax, k in zip(axes, others):
            so = slice(oi * n, (oi + 1) * n)
            # the original is drawn larger and underneath, so where a rewrite coincides
            # with it a gray halo stays visible -- otherwise "identical" and "missing" look alike
            ax.scatter(P[so, 0], P[so, 1], s=16, alpha=0.30, color="0.60", marker="o",
                       edgecolors="black", linewidths=0.12, label="original")
            j = names.index(k); sl = slice(j * n, (j + 1) * n)
            t, c, m = lab[k]
            ax.scatter(P[sl, 0], P[sl, 1], s=3.5, alpha=0.55, color=c, marker=m,
                       edgecolors="black", linewidths=0.10, label=t)
            probe = _probe_acc(ds, k)
            _panel(ax, "abc"[others.index(k)], t + (f", probe {probe:.2f}" if probe is not None else ""))
            ax.set_xlabel("PC 1", fontsize=7); ax.tick_params(labelsize=6)
        axes[0].set_ylabel("PC 2", fontsize=7)
        fig.tight_layout()
        fig.savefig(F / f"fig_representation_{ds}.pdf")
        fig.savefig(F / f"fig_representation_{ds}.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    fig_diagnosis(); fig_composition(); fig_flock()
    fig_depth_axis(); fig_remedy_map(); fig_rank_migration(); fig_purity_sweep(); fig_representation_space()
    print("figures:", sorted(p.name for p in F.glob("*.pdf")))
