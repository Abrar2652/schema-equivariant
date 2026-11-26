"""Are scores under consistent conditioning equal between the original and the
fully inverted view, up to floating point? Runs the exp02 pipeline on CPU with deterministic
algorithms and compares the raw score matrices entry by entry."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
torch.use_deterministic_algorithms(True)
from experiments.exp02_inversion_mechanism import build_variant, evaluate  # noqa: E402
from experiments.exp01_brittleness import load_source_kg, pick_query_relations  # noqa: E402
from schema_shift.adapters.ultra_variants import UltraConsistentQueryRelation  # noqa: E402
from schema_shift.rewrites.inverse import RelationInversion  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="CoDExSmall"); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--ckpt", default=str(ROOT / "third_party" / "ultra" / "ckpts" / "ultra_4g.pth"))
ap.add_argument("--root", default=str(ROOT / "third_party" / "ultra" / "kg-datasets")); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
device = torch.device("cpu")
kg, ev, filt = load_source_kg(a.dataset, a.root)
Q = pick_query_relations(ev, kg.num_relations, 10)
src = ev[torch.isin(ev[:, 1], torch.tensor(Q))]
g = torch.Generator(); g.manual_seed(a.seed); src = src[torch.randperm(len(src), generator=g)[: a.n]]
m = build_variant(UltraConsistentQueryRelation, a.ckpt, device).eval()
with torch.no_grad():
    base = evaluate(m, kg, src, filt, None, device, 8, len(src))
    inv = evaluate(m, kg, src, filt, RelationInversion(seed=a.seed, fraction=1.0), device, 8, len(src))
S0, S1 = base["scores"].double(), inv["scores"].double()
d = (S0 - S1).abs()
rep = {"dataset": a.dataset, "n_queries": int(len(src)), "score_matrix": list(S0.shape),
       "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
       "frac_entries_exactly_equal": float((d == 0).double().mean()),
       "frac_entries_within_1e-5": float((d <= 1e-5).double().mean()),
       "frac_queries_same_argmax": float((S0.argmax(1) == S1.argmax(1)).double().mean()),
       "score_scale_mean_abs": float(S0.abs().mean()),
       "mrr_original": base["metrics"]["mrr"], "mrr_inverted": inv["metrics"]["mrr"],
       "evc": float((base["top1"] == inv["top1"]).double().mean())}
print(json.dumps(rep, indent=2))
out = ROOT / "results" / "metrics" / f"{a.dataset}_score_equality_consistent_cpu_seed{a.seed}.json"
out.write_text(json.dumps(rep, indent=2)); print("wrote", out)
