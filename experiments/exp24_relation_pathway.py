"""How much of the measured reification effect flows through the anchor-conditioned
entity pathway (the setting of the depth theorem) versus the graph-level relation encoder?

Splice test. Score the reified view with ULTRA as shipped, and again with the relation representations
of every *kept* relation (and its inverse) replaced by the representations the relation encoder computes
on the ORIGINAL graph for the same query. Only the fresh role relations keep their reified-graph
representations. If the drop survives the splice, it is carried by the entity pathway over the
rewritten graph -- the pathway the theorem bounds. If it vanishes, the relation encoder carried it.
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party" / "ultra"))
import torch
from ultra.models import Ultra  # noqa: E402
from experiments.exp01_brittleness import load_source_kg  # noqa: E402
from experiments.exp02_inversion_mechanism import build_variant  # noqa: E402
from experiments.exp05_kfold import stratified_folds  # noqa: E402
from schema_shift.adapters.ultra_adapter import FilterIndex, kg_to_ultra_data, ranking_metrics, score_view  # noqa: E402
from schema_shift.rewrites.reification import Reification  # noqa: E402
from metrics.consistency import equivalent_view_consistency  # noqa: E402


class UltraSplicedRelations(Ultra):
    """Ultra whose kept-relation representations come from a reference (original) relation graph."""
    ref_graph = None      # relation graph of the original view (on device)
    rel_map = None        # LongTensor over the view's relation-graph nodes: original node id or -1

    def forward(self, data, batch):
        q_view = batch[:, 0, 2]
        reps = self.relation_model(data.relation_graph, query=q_view)          # (B, 2R_view, d)
        q_orig = self.rel_map[q_view]
        assert bool((q_orig >= 0).all()), "query relations are never rewritten, so they must map"
        ref = self.relation_model(self.ref_graph, query=q_orig)                 # (B, 2R_orig, d)
        idx = (self.rel_map >= 0).nonzero().squeeze(1)
        reps = reps.clone(); reps[:, idx] = ref[:, self.rel_map[idx]]
        return self.entity_model(data, reps, batch)


def evaluate(model, kg, eval_src, filter_triples, rewrite, device, bs):
    if rewrite is None:
        view_kg, eval_view, vfilter, view = kg, eval_src, FilterIndex(filter_triples), None
        flipped = torch.zeros(len(eval_src), dtype=torch.bool)
    else:
        view = rewrite.transform(kg)
        if hasattr(rewrite, "bind_manifest"):
            rewrite.bind_manifest(view)
        view_kg = view.kg; rm = view.manifest.relation_map
        eval_view = rewrite.map_direct_triples(eval_src, rm)
        assert len(eval_view) == len(eval_src), "every query relation must stay direct"
        vfilter = FilterIndex(rewrite.map_direct_triples(filter_triples, rm))
        drm = rewrite.direct_relation_map(rm)
        flipped = torch.tensor([drm[int(r)][1] for r in eval_src[:, 1]])
    data = kg_to_ultra_data(view_kg, eval_view)
    out = score_view(model, data, eval_view, eval_view, vfilter, view_kg.num_semantic_nodes, device, bs, flipped=flipped)
    return {"metrics": ranking_metrics(torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])),
            "top1": torch.cat([out["sem_tail_top1"], out["sem_head_top1"]]), "data": data, "view": view}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"))
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-eval-per-fold", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    a = ap.parse_args()
    device = torch.device(f"cuda:{a.gpu}")
    kg, ev, filt = load_source_kg(a.dataset, a.root)
    folds = stratified_folds(ev, kg.num_relations, a.folds, a.seed)
    plain = build_variant(Ultra, a.ckpt, device).eval()
    spliced = build_variant(UltraSplicedRelations, a.ckpt, device).eval()
    report = {"dataset": a.dataset, "checkpoint": Path(a.ckpt).name, "folds": []}
    pooled = {"original": [], "reified": [], "reified_spliced": []}; pooled_t1 = {k: [] for k in pooled}
    for fi, Q in enumerate(folds):
        pool = [r for r in range(kg.num_relations) if r not in set(Q)]
        sel = ev[torch.isin(ev[:, 1], torch.tensor(Q))]
        if len(sel) == 0: continue
        if a.max_eval_per_fold and len(sel) > a.max_eval_per_fold:
            g = torch.Generator(); g.manual_seed(a.seed + fi); sel = sel[torch.randperm(len(sel), generator=g)[: a.max_eval_per_fold]]
        rw = Reification(seed=a.seed, scope="context", reify_relations=pool)
        t0 = time.time()
        with torch.no_grad():
            base = evaluate(plain, kg, sel, filt, None, device, a.batch_size)
            reif = evaluate(plain, kg, sel, filt, rw, device, a.batch_size)
            # relation map: view relation-graph node -> original relation-graph node
            rm = reif["view"].manifest.relation_map
            R_o, R_v = kg.num_relations, reif["view"].kg.num_relations
            assert base["data"].relation_graph.num_nodes == 2 * R_o and reif["data"].relation_graph.num_nodes == 2 * R_v
            m = torch.full((2 * R_v,), -1, dtype=torch.long)
            for r, r2 in rm.direct.items():
                m[r2] = r; m[r2 + R_v] = r + R_o
            spliced.ref_graph = base["data"].relation_graph.to(device); spliced.rel_map = m.to(device)
            spl = evaluate(spliced, kg, sel, filt, rw, device, a.batch_size)
        rec = {"fold": fi, "n": int(len(sel)), "kept_relations": len(rm.direct), "rewritten_relations": len(rm.expanded)}
        for name, res in (("original", base), ("reified", reif), ("reified_spliced", spl)):
            rec[name] = {"mrr": res["metrics"]["mrr"], "evc": (1.0 if name == "original" else equivalent_view_consistency(base["top1"], res["top1"]))}
            pooled[name].append(res["metrics"]["mrr"]); pooled_t1[name].append(res["top1"])
        drop = rec["original"]["mrr"] - rec["reified"]["mrr"]
        rec["fraction_of_drop_removed_by_splice"] = (rec["reified_spliced"]["mrr"] - rec["reified"]["mrr"]) / drop if drop > 1e-9 else None
        report["folds"].append(rec)
        print(f"[fold {fi}] n={len(sel)} original {rec['original']['mrr']:.4f} | reified {rec['reified']['mrr']:.4f} "
              f"(EVC {rec['reified']['evc']:.3f}) | reified+spliced relation reps {rec['reified_spliced']['mrr']:.4f} "
              f"(EVC {rec['reified_spliced']['evc']:.3f}) | drop removed by splice: {rec['fraction_of_drop_removed_by_splice']} "
              f"[{time.time()-t0:.0f}s]", flush=True)
    base_t1 = torch.cat(pooled_t1["original"])
    report["pooled"] = {k: {"mrr_mean_over_folds": sum(v) / len(v),
                            "evc": (1.0 if k == "original" else equivalent_view_consistency(base_t1, torch.cat(pooled_t1[k])))}
                        for k, v in pooled.items()}
    out = Path(a.out) / f"{a.dataset}_relation_pathway_splice_seed{a.seed}.json"
    out.write_text(json.dumps(report, indent=2)); print("pooled:", json.dumps(report["pooled"])); print("wrote", out)


if __name__ == "__main__":
    main()
