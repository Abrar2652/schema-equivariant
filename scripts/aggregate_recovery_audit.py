"""Aggregate exact-recovery audit rows into CSV tables + a compact summary."""
import csv, glob, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results" / "recovery_audit"
rows = []
for f in sorted(D.glob("*.jsonl")) + sorted((D.parent / "recovery_audit_position_indexed").glob("*.jsonl")):
    for line in f.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
cols = ["graph", "view", "fold", "seed", "variant", "support", "purity", "policy", "passes", "stop_reason",
        "missing_edges", "spurious_edges", "genuine_nodes_collapsed", "residual_mediators", "relation_bijection",
        "relations_inverted", "exact_recovery", "view_nodes", "view_triples", "src_hash", "view_hash", "final_hash"]
out = []
for r in rows:
    for pol, v in r["policies"].items():
        out.append({"graph": r["graph"], "view": r["instance"], "fold": r["fold"], "seed": r["seed"], "variant": r["variant"],
                    "support": r["support"], "purity": r["purity"], "policy": pol, "passes": v.get("passes_applied"),
                    "stop_reason": v.get("stop_reason"), "missing_edges": v.get("missing_edges"),
                    "spurious_edges": v.get("spurious_edges"),
                    "genuine_nodes_collapsed": v.get("genuine_nodes_collapsed_total", 0),
                    "residual_mediators": v.get("residual_mediators"), "relation_bijection": v.get("relation_bijection"),
                    "relations_inverted": v.get("relations_inverted"),
                    "exact_recovery": (v.get("missing_edges") == 0 and v.get("spurious_edges") == 0
                                       and v.get("residual_mediators") == 0 and bool(v.get("relation_bijection"))
                                       and v.get("relations_inverted") == 0),
                    "view_nodes": r["view_nodes"], "view_triples": r["view_triples"], "src_hash": r["src_hash"],
                    "view_hash": r["view_hash"], "final_hash": v.get("graph_hash", r["view_hash"])})
with open(D / "exact_recovery.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
# compact summary: per (graph, view, variant, s, tau, policy): instances, exact count, max residual/fp
agg = defaultdict(lambda: defaultdict(list))
for o in out:
    agg[(o["graph"], o["view"], o["variant"], o["support"], o["purity"], o["policy"])]["rows"].append(o)
summ = []
for k, v in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
    rs = v["rows"]
    summ.append({"graph": k[0], "view": k[1], "variant": k[2], "support": k[3], "purity": k[4], "policy": k[5],
                 "instances": len(rs), "exact": sum(bool(x["exact_recovery"]) for x in rs),
                 "missing_max": max(x["missing_edges"] or 0 for x in rs), "spurious_max": max(x["spurious_edges"] or 0 for x in rs),
                 "residual_range": f"{min(x['residual_mediators'] or 0 for x in rs)}-{max(x['residual_mediators'] or 0 for x in rs)}",
                 "genuine_collapsed_range": f"{min(x['genuine_nodes_collapsed'] for x in rs)}-{max(x['genuine_nodes_collapsed'] for x in rs)}",
                 "stop": ",".join(sorted({x["stop_reason"] for x in rs})),
                 "passes": ",".join(sorted({str(x["passes"]) for x in rs}))})
with open(D / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
# A vs B acceptance difference and shared-role coupling, first pass
e0 = []
byinst = defaultdict(dict)
for r in rows:
    byinst[(r["graph"], r["instance"], r["fold"], r["seed"], r["support"], r["purity"])][r["variant"]] = r
for k, d in sorted(byinst.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
    if "A" not in d:
        continue
    def first(r):
        pp = [p for p in r["per_pass"] if p.get("collapsed", 0) > 0]
        return pp[0] if pp else None
    a, b = first(d["A"]), first(d["B"]) if "B" in d else None
    ka = a["keys"] if a else {}
    e0.append({"graph": k[0], "view": k[1], "fold": k[2], "seed": k[3], "support": k[4], "purity": k[5],
               "keys": ka.get("keys"), "keys_supported": ka.get("keys_supported"), "keys_accepted_A": ka.get("keys_accepted"),
               "keys_rejected_support": ka.get("keys_rejected_support"), "keys_rejected_purity_A": ka.get("keys_rejected_purity"),
               "roles_shared_supported_and_unsupported": ka.get("roles_shared_supported_and_unsupported"),
               "rare_key_candidates_on_shared_roles": ka.get("rare_key_candidates_on_shared_roles"),
               "collapsed_first_pass_A": a["collapsed"] if a else 0,
               "collapsed_first_pass_B": (b["collapsed"] if b else 0) if "B" in d else None,
               "keys_accepted_B": (b["keys"]["keys_accepted"] if b else 0) if "B" in d else None,
               "final_graph_equal_A_B": (d["A"]["policies"]["iterate_cap6"].get("graph_hash", "v") ==
                                         d["B"]["policies"]["iterate_cap6"].get("graph_hash", "v")) if "B" in d else None,
               "genuine_collapsed_A": d["A"]["policies"]["iterate_cap6"].get("genuine_nodes_collapsed_total", 0),
               "genuine_collapsed_B": d["B"]["policies"]["iterate_cap6"].get("genuine_nodes_collapsed_total", 0) if "B" in d else None})
with open(D / "acceptance_difference.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e0[0])); w.writeheader(); w.writerows(e0)
if len(sys.argv) > 1:
    for s in summ:
        if s["purity"] == 0.9 and s["policy"] in ("single_pass", "iterate_cap6"):
            print(f"{s['graph']:<14}{s['view']:<17}{s['variant']} s={s['support']} {s['policy']:<13} exact {s['exact']}/{s['instances']}"
                  f" miss<= {s['missing_max']:<6} spur<= {s['spurious_max']:<6} resid {s['residual_range']:<9} genuine {s['genuine_collapsed_range']:<7} stop {s['stop']} passes {s['passes']}")
    print("\nE0 instances where A and B differ (s, tau=0.9):")
    for x in e0:
        if x["purity"] == 0.9 and x["final_graph_equal_A_B"] is False:
            print("  ", {k: x[k] for k in ("graph", "view", "fold", "seed", "support", "collapsed_first_pass_A", "collapsed_first_pass_B", "genuine_collapsed_A", "genuine_collapsed_B", "roles_shared_supported_and_unsupported")})
    tot = [x for x in e0 if x["purity"] == 0.9 and x["final_graph_equal_A_B"] is not None]
    print(f"\nA==B final graph on {sum(bool(x['final_graph_equal_A_B']) for x in tot)}/{len(tot)} instance-settings")
