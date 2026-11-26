"""Smoke test: score the original view of a graph with ULTRA, MOTIF and TRIX.

Checks that the two extra backbones load, run on this GPU through the chunked
kernel, and reproduce sensible zero-shot MRR before they are used in the K-fold
diagnosis (exp05 --backbone).
"""
import argparse, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp01_brittleness import build_model, load_source_kg  # noqa: E402
from schema_shift.adapters.ultra_adapter import kg_to_ultra_data, score_view, ranking_metrics, FilterIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CoDExSmall")
    ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--backbones", default="ultra,motif,trix")
    ap.add_argument("--motif-triton", type=int, default=1)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    kg, ev, ft = load_source_kg(args.dataset, args.root)
    g = torch.Generator(); g.manual_seed(0)
    sel = ev[torch.randperm(len(ev), generator=g)[: args.n]]
    for name in args.backbones.split(","):
        t0 = time.time()
        try:
            if name == "ultra":
                model = build_model(str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_3g.pth"), device)
                data = kg_to_ultra_data(kg, sel)
            elif name == "motif":
                from schema_shift.adapters.motif_adapter import build_motif, kg_to_motif_data
                model = build_motif(device=device, use_triton=bool(args.motif_triton))
                data = kg_to_motif_data(kg, sel)
            elif name == "trix":
                from schema_shift.adapters.trix_adapter import build_trix, kg_to_trix_data
                model = build_trix(device=device)
                data = kg_to_trix_data(kg, sel)
            else:
                raise ValueError(name)
            out = score_view(model, data, sel, sel, FilterIndex(ft), kg.num_semantic_nodes, device, args.batch_size)
            r = torch.cat([out["sem_tail_rank"], out["sem_head_rank"]])
            m = ranking_metrics(r)
            print(f"[{name:<5}] {args.dataset} n={len(sel)} MRR {m['mrr']:.4f} H@1 {m['hits@1']:.4f} H@10 {m['hits@10']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:  # report and continue with the next backbone
            import traceback; traceback.print_exc()
            print(f"[{name:<5}] FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
