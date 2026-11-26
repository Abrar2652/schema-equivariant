"""Score ``schema_shift`` views with FLOCK (ICLR 2026), the conceptual base paper.

FLOCK's evaluation API is the same shape as ULTRA's (``model(data, batch)`` over
``all_negative`` batches), so the fairness machinery in ``ultra_adapter`` carries
over unchanged: semantic-only candidates, filter sets mapped rather than
recomputed, and slots realigned to semantic questions.

Two things are different and both matter.

**FLOCK is stochastic.** It samples random walks, so scoring the *same* view
twice gives different top-1 answers. Cross-view EVC is therefore only
interpretable against a within-view floor: re-score the original view with a
different sampling seed and measure EVC against itself. Anything at or below that
floor is sampling noise, not schema sensitivity.

**FLOCK's walk budget is chosen per graph size.** The paper scales the base walk
count with |V| and |E|, and reification inflates both. Holding ``walk_num`` fixed
across views isolates the schema effect; scaling it per view hands the rewritten
view *more* compute, so degradation that survives scaling is the stronger result.
Both are exposed here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_FLOCK = Path(__file__).resolve().parents[2] / "third_party" / "flock"
for p in (str(_FLOCK), str(_FLOCK / "src_entity")):
    if p not in sys.path:
        sys.path.insert(0, p)

from torch_geometric.data import Data  # noqa: E402

from schema_shift.core.kg import KG  # noqa: E402


def _flock_modules():
    """Imported lazily: FLOCK and ULTRA both expose a top-level ``flock``/``ultra``."""
    from flock import tasks as flock_tasks
    from flock.models import Flock
    return flock_tasks, Flock


DEFAULT_MODEL_CFG = {
    "verbose": False, "test_samples": 16,
    "walk_num": 16, "walk_len": 128, "record_neighbors": False,
    "refinements": 6, "attention_scatter": True, "attention_scatter_n_heads": 4,
    "additive_refinement": True, "embed_only_first_refinement": False,
    "embedding_tying_across_refinements": False,
    "parameter_tying_across_refinements": False,
    "net": "gru", "hidden_dim": 64, "n_layers": 1, "dtype": "float32",
}


def build_flock(ckpt: str, device, **overrides):
    _, Flock = _flock_modules()
    cfg = dict(DEFAULT_MODEL_CFG)
    cfg.update(overrides)
    model = Flock(model_cfg=cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def kg_to_flock_data(kg: KG, target_triples: torch.Tensor, device=None) -> Data:
    """FLOCK needs no relation graph -- just the inverse-augmented edge set.

    FLOCK reads ``data.device`` as a plain attribute (its own datasets set it at
    construction), so it has to be carried on the Data object rather than left to
    ``.to()``.
    """
    h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
    base = torch.stack([h, t], dim=0)
    return Data(
        edge_index=torch.cat([base, base.flip(0)], dim=1),
        edge_type=torch.cat([r, r + kg.num_relations]),
        num_nodes=kg.num_nodes,
        target_edge_index=torch.stack([target_triples[:, 0], target_triples[:, 2]], dim=0),
        target_edge_type=target_triples[:, 1],
        # FLOCK calls ``data.num_relations.item()``, so this must be a tensor --
        # ULTRA's loaders happen to store it that way and FLOCK relies on it.
        num_relations=torch.tensor(kg.num_relations * 2),
        device=device if device is not None else torch.device("cpu"),
    )


def scaled_walk_num(kg: KG, base_walk_num: int, ref_nodes: float, ref_edges: float,
                    lo: int = 4, hi: int = 512) -> int:
    """FLOCK's test-time walk-count rule: scale by the harmonic mean of size ratios."""
    v = kg.num_nodes / ref_nodes
    e = (2 * kg.num_triples) / ref_edges
    harm = 2.0 / (1.0 / max(v, 1e-9) + 1.0 / max(e, 1e-9))
    n = base_walk_num * harm
    n = 2 ** round(torch.log2(torch.tensor(max(n, 1.0))).item())
    return int(min(max(n, lo), hi))


@torch.no_grad()
def score_view_flock(model, data: Data, target_triples_view: torch.Tensor,
                     target_triples_src: torch.Tensor, filter_index,
                     num_semantic: int, device, batch_size: int = 8,
                     keep_scores: bool = False,
                     flipped: torch.Tensor | None = None,
                     seed: int | None = None) -> dict:
    flock_tasks, _ = _flock_modules()
    data = data.to(device)
    data.device = device  # PyG's .to() moves tensors; this attribute is a plain value
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    recs = {k: [] for k in ("tail_rank", "head_rank", "tail_negatives",
                            "head_negatives", "tail_top1", "head_top1")}
    st, sh = [], []
    for start in range(0, len(target_triples_view), batch_size):
        tv = target_triples_view[start:start + batch_size].to(device)
        ts = target_triples_src[start:start + batch_size]
        batch = torch.stack([tv[:, 0], tv[:, 2], tv[:, 1]], dim=1)
        # Score only the semantic candidate universe. Fresh mediator nodes are never
        # legal answers and are masked out anyway; scoring them costs FLOCK a
        # (B, |V|, d) tensor per ensemble pass, which is a 17 GB allocation on a
        # reified DBpedia100k view (577k nodes) and OOMs. Restricting the candidate
        # axis to [0, num_semantic) is numerically identical for every metric we
        # report and 6x smaller on that graph.
        B = batch.shape[0]
        cand = torch.arange(num_semantic, device=device)
        r_idx = batch[:, 2].unsqueeze(-1).expand(B, num_semantic)
        t_batch = torch.stack([batch[:, 0].unsqueeze(-1).expand(B, num_semantic), cand.unsqueeze(0).expand(B, -1), r_idx], dim=-1)
        h_batch = torch.stack([cand.unsqueeze(0).expand(B, -1), batch[:, 1].unsqueeze(-1).expand(B, num_semantic), r_idx], dim=-1)
        t_pred = model(data, t_batch)
        h_pred = model(data, h_batch)
        # Same guard as the ULTRA adapter: non-finite scores rank the positive first and
        # fake a perfect result (a matched-noise floor of MRR 0.80 on FB15k-237 was exactly
        # this). Fail loudly rather than record it.
        if not (torch.isfinite(t_pred).all() and torch.isfinite(h_pred).all()):
            raise FloatingPointError(
                f"FLOCK produced non-finite scores at rows {start}:{start + batch_size} "
                f"(tail {int((~torch.isfinite(t_pred)).sum())}, head {int((~torch.isfinite(h_pred)).sum())}); "
                f"|V|={data.num_nodes} candidates={num_semantic}")
        t_mask, h_mask = filter_index.masks(ts, num_semantic, num_semantic, device)
        recs["tail_rank"].append(flock_tasks.compute_ranking(t_pred, tv[:, 2], t_mask).cpu())
        recs["head_rank"].append(flock_tasks.compute_ranking(h_pred, tv[:, 0], h_mask).cpu())
        recs["tail_negatives"].append(t_mask.sum(-1).cpu())
        recs["head_negatives"].append(h_mask.sum(-1).cpu())
        recs["tail_top1"].append(t_pred[:, :num_semantic].argmax(-1).cpu())
        recs["head_top1"].append(h_pred[:, :num_semantic].argmax(-1).cpu())
        if keep_scores:
            st.append(t_pred[:, :num_semantic].float().cpu())
            sh.append(h_pred[:, :num_semantic].float().cpu())

    out = {k: torch.cat(v) for k, v in recs.items()}
    if keep_scores:
        out["tail_scores"], out["head_scores"] = torch.cat(st), torch.cat(sh)
    if flipped is None:
        flipped = torch.zeros(len(target_triples_view), dtype=torch.bool)
    f = flipped[: out["tail_rank"].shape[0]]
    pick = lambda a, b: torch.where(f, b, a)  # noqa: E731
    out["sem_tail_rank"] = pick(out["tail_rank"], out["head_rank"])
    out["sem_head_rank"] = pick(out["head_rank"], out["tail_rank"])
    out["sem_tail_top1"] = pick(out["tail_top1"], out["head_top1"])
    out["sem_head_top1"] = pick(out["head_top1"], out["tail_top1"])
    if keep_scores:
        fs = f[: out["tail_scores"].shape[0]].unsqueeze(-1)
        out["sem_tail_scores"] = torch.where(fs, out["head_scores"], out["tail_scores"])
        out["sem_head_scores"] = torch.where(fs, out["tail_scores"], out["head_scores"])
    return out
