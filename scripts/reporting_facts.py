"""Reporting and provenance facts read from archived result artifacts (no model runs).

Writes results/reporting/reporting_facts.json:
  finetune_runs   exact per-run MRR for every learned-remedy run (replaces mean +- sd with n=2)
  scr             per-seed rewrite loss, deletion loss, per-seed ratio, ratio of pooled losses
  complex_scr     the same for the four complex-query runs
  preliminary     archived artifacts behind two numbers the earlier text called preliminary
"""
import json, glob, re, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; M = ROOT / "results" / "metrics"
out = {}
runs = []
for f in sorted(M.glob("*_schematrain_fold*_seed*.json")):
    d = json.loads(f.read_text()); m = re.match(r"(.+?)_schematrain_fold(\d+)_seed(\d+)", f.name)
    for cfg, row in d["records"].items():
        runs.append({"dataset": m[1], "fold": int(m[2]), "seed": int(m[3]), "steps": d.get("steps"), "config": cfg,
                     **{v: x["mrr"] for v, x in row.items() if not v.startswith("_")}, "artifact": f.name})
out["finetune_runs"] = runs
scr = []
for ds, n in [("CoDExSmall", 1200), ("DBpedia100k", 1000), ("WN18RR", 600), ("Hetionet", 500), ("AristoV4", 600), ("ConceptNet100k", 1200)]:
    per = []
    for sd in (0, 1):
        f = M / f"{ds}_kfold5_ultra_3g_n{n}_seed{sd}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text()); p = d["pooled"]
        o, r, dl = p["original"]["mrr"], p["T2_reified"]["mrr"], p["FLOOR_deleted"]["mrr"]
        per.append({"seed": sd, "n_queries": p["original"]["n"], "original": o, "reified": r, "deleted": dl,
                    "rewrite_loss": o - r, "deletion_loss": o - dl,
                    "deletion_loss_ci": [-d["evidence_dependence"]["ci_high"], -d["evidence_dependence"]["ci_low"]],
                    "deletion_precondition_met": d["evidence_matters"],
                    "ratio": (o - r) / (o - dl) if d["evidence_matters"] else None, "artifact": f.name})
    full_split_duplicate = len(per) == 2 and per[0]["original"] == per[1]["original"] and per[0]["reified"] == per[1]["reified"]
    ok = all(x["deletion_precondition_met"] for x in per)
    scr.append({"dataset": ds, "per_seed": per,
                "seeds_are_identical_full_split_runs": full_split_duplicate,
                "mean_of_ratios": st.mean(x["ratio"] for x in per) if ok else None,
                "ratio_of_pooled_losses": (sum(x["rewrite_loss"] * x["n_queries"] for x in per)
                                           / sum(x["deletion_loss"] * x["n_queries"] for x in per)) if ok else None,
                "interval": "not computable from archived summaries (per-query ranks were not saved); "
                            "recomputed with a triple-clustered bootstrap from the paired-evaluation runs (see scripts/schema_cost_ratio_intervals.py)"})
out["scr"] = scr
cq = []
for f in sorted(M.glob("FB15k237LogicalQuery_schema_fold*")):
    d = json.loads(f.read_text()); R = d["records"]
    keys = list(R)
    o = R["original"]["mrr"]; rk = next(k for k in keys if "reif" in k.lower() or k.startswith("T2")); dk = next(k for k in keys if "delet" in k.lower())
    cq.append({"artifact": f.name, "n_queries": R["original"]["n_queries"], "original": o, "reified": R[rk]["mrr"], "deleted": R[dk]["mrr"],
               "rewrite_loss": o - R[rk]["mrr"], "deletion_loss": o - R[dk]["mrr"], "ratio": (o - R[rk]["mrr"]) / (o - R[dk]["mrr"])})
out["complex_scr"] = {"per_run": cq, "mean_of_ratios": st.mean(x["ratio"] for x in cq),
                      "ratio_of_pooled_losses": sum(x["rewrite_loss"] * x["n_queries"] for x in cq) / sum(x["deletion_loss"] * x["n_queries"] for x in cq),
                      "min_deletion_loss": min(x["deletion_loss"] for x in cq)}
pre = {}
for sd in (0, 1):
    f = M / f"FB15k237_freebase_cvt_canon_purity0.9_motifs-reification_kfold5_seed{sd}.json"
    p = json.loads(f.read_text())["pooled"]
    pre[f"reification_only_normalizer_FB_seed{sd}"] = {"expanded": p["REAL_cvt_expanded"]["mrr"], "expanded+reification-only normalizer": p["REAL_cvt+canon"]["mrr"],
                                                       "n": p["REAL_cvt+canon"]["n"], "artifact": f.name}
f0 = M / "FB15k237_freebase_cvt_canon_kfold5_seed0.json"
if f0.exists():
    p = json.loads(f0.read_text())["pooled"]
    pre["older_run_without_purity_FB_seed0"] = {k: v["mrr"] for k, v in p.items() if "cvt" in k.lower()} | {"artifact": f0.name}
log = ROOT / "logs" / "flock_codexsmall.log"
pre["flock_codexsmall_full_split"] = {"artifact": "logs/flock_codexsmall.log",
                                      "lines": [l.strip() for l in log.read_text().splitlines() if re.search(r"mrr|hits@10|num_walk|ensemble|n_walk", l)][-8:]}
out["preliminary"] = pre
o = ROOT / "results" / "reporting"; o.mkdir(parents=True, exist_ok=True)
(o / "reporting_facts.json").write_text(json.dumps(out, indent=1))
for x in scr: print(x["dataset"], [round(y["ratio"], 3) if y["ratio"] else None for y in x["per_seed"]], x["mean_of_ratios"], x["ratio_of_pooled_losses"], "dup" if x["seeds_are_identical_full_split_runs"] else "")
print("complex", [(round(x["ratio"], 2), round(x["deletion_loss"], 4)) for x in cq], out["complex_scr"]["mean_of_ratios"], out["complex_scr"]["ratio_of_pooled_losses"])
print(json.dumps(pre, indent=1)[:1500])
