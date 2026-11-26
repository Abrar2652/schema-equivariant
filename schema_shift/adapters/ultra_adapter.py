"""Bridge between ``schema_shift.KG`` and ULTRA's PyG data / scoring API.

ULTRA conventions this file relies on (verified in ``ultra/datasets.py``):

* ``edge_index`` rows are ``[head; tail]``; the message graph is symmetrised by
  appending ``edge_index.flip(0)`` with ``edge_type + num_relations``, and
  ``Data.num_relations`` is therefore ``2R``.
* ``model(data, batch)`` takes ``batch`` of shape ``(B, C, 3)`` with columns
  ``(h, t, r)`` and returns scores of shape ``(B, C)``.
* ``tasks.compute_ranking(pred, target, mask)`` counts candidates scoring at
  least as high as the positive *among those flagged True in mask*.

Fairness rules enforced here, not left to the caller:

* the primary ranking universe is the semantic entity set, so fresh
  representation nodes can never displace a true answer;
* the filtered set is **mapped from the source graph**, never recomputed on the
  rewritten graph -- recomputing it would change MRR for reasons unrelated to
  the model.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.data import Data

_ULTRA = Path(__file__).resolve().parents[2] / "third_party" / "ultra"
if str(_ULTRA) not in sys.path:
    sys.path.insert(0, str(_ULTRA))

from ultra import tasks  # noqa: E402
from ultra.tasks import build_relation_graph  # noqa: E402

from schema_shift.core.kg import KG  # noqa: E402


def kg_to_ultra_data(kg: KG, target_triples: torch.Tensor) -> Data:
    """Build ULTRA's ``Data`` (message graph + inverse augmentation + relation graph).

    ``target_triples`` are ``(h, r, t)`` rows already expressed in *this* view's
    relation ids.
    """
    h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
    base = torch.stack([h, t], dim=0)
    edge_index = torch.cat([base, base.flip(0)], dim=1)
    edge_type = torch.cat([r, r + kg.num_relations])

    data = Data(
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=kg.num_nodes,
        target_edge_index=torch.stack([target_triples[:, 0], target_triples[:, 2]], dim=0),
        target_edge_type=target_triples[:, 1],
        num_relations=kg.num_relations * 2,
    )
    return build_relation_graph(data)


class FilterIndex:
    """Filtered-evaluation answer sets, taken from the SOURCE graph and reused verbatim."""

    def __init__(self, triples: torch.Tensor) -> None:
        self.tails: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.heads: dict[tuple[int, int], set[int]] = defaultdict(set)
        # numpy round-trip: ~5x faster than .tolist() on the 300k-triple filtered
        # sets, and this is rebuilt once per view per fold
        arr = triples.numpy() if triples.is_cpu else triples.cpu().numpy()
        for a, rel, b in arr:
            self.tails[(int(a), int(rel))].add(int(b))
            self.heads[(int(rel), int(b))].add(int(a))

    def masks(self, batch_src: torch.Tensor, num_nodes: int, num_semantic: int,
              device) -> tuple[torch.Tensor, torch.Tensor]:
        """``batch_src`` is (B,3) of SOURCE-space ``(h, r, t)``.

        Returns ``(t_mask, h_mask)`` of shape (B, num_nodes): True marks a valid
        negative candidate -- i.e. a semantic entity that is not a known answer
        and not the positive itself.
        """
        B = batch_src.shape[0]
        t_mask = torch.zeros(B, num_nodes, dtype=torch.bool)
        h_mask = torch.zeros(B, num_nodes, dtype=torch.bool)
        t_mask[:, :num_semantic] = True
        h_mask[:, :num_semantic] = True
        for i, (a, rel, b) in enumerate(batch_src.tolist()):
            t_mask[i, list(self.tails[(a, rel)])] = False
            h_mask[i, list(self.heads[(rel, b)])] = False
        return t_mask.to(device), h_mask.to(device)


@torch.no_grad()
def score_view(
    model,
    data: Data,
    target_triples_view: torch.Tensor,
    target_triples_src: torch.Tensor,
    filter_index: FilterIndex,
    num_semantic: int,
    device,
    batch_size: int = 16,
    keep_scores: bool = False,
    flipped: torch.Tensor | None = None,
) -> dict:
    """Rank every evaluation query in one view. Returns per-query records.

    ``target_triples_view`` are in this view's relation ids (what the model sees);
    ``target_triples_src`` are the same facts in source ids (what the filter and
    the cross-view pairing use).
    """
    model.eval()
    data = data.to(device)
    n_nodes = data.num_nodes

    recs: dict[str, list] = {"tail_rank": [], "head_rank": [],
                             "tail_negatives": [], "head_negatives": [],
                             "tail_top1": [], "head_top1": []}
    scores_t: list[torch.Tensor] = []
    scores_h: list[torch.Tensor] = []

    for start in range(0, len(target_triples_view), batch_size):
        tv = target_triples_view[start:start + batch_size].to(device)
        ts = target_triples_src[start:start + batch_size]
        # ULTRA batch layout is (h, t, r)
        batch = torch.stack([tv[:, 0], tv[:, 2], tv[:, 1]], dim=1)
        t_batch, h_batch = tasks.all_negative(data, batch)
        t_pred = model(data, t_batch)
        h_pred = model(data, h_batch)

        # Non-finite scores do not raise -- they silently fake a perfect result.
        # `compute_ranking` counts (pos_pred <= pred), and NaN <= NaN is False, so an
        # all-NaN row ranks the positive 1st and reports MRR ~1.0 with EVC 0.0.
        # DBpedia100k reified produced exactly that. Fail loudly instead.
        if not (torch.isfinite(t_pred).all() and torch.isfinite(h_pred).all()):
            bad_t = int((~torch.isfinite(t_pred)).sum())
            bad_h = int((~torch.isfinite(h_pred)).sum())
            raise FloatingPointError(
                f"non-finite scores at rows {start}:{start + batch_size} "
                f"(tail {bad_t}/{t_pred.numel()}, head {bad_h}/{h_pred.numel()}); "
                f"graph |V|={n_nodes} |E|={data.edge_index.shape[1]} "
                f"R={int(data.num_relations)}")

        t_mask, h_mask = filter_index.masks(ts, n_nodes, num_semantic, device)
        if int(t_mask.sum()) == 0 or int(h_mask.sum()) == 0:
            raise ValueError(
                f"empty candidate mask at rows {start}:{start + batch_size}; "
                f"num_semantic={num_semantic}, n_nodes={n_nodes} -- every candidate "
                "was filtered out, which would report rank 1 for everything")
        pos_h, pos_t = tv[:, 0], tv[:, 2]
        recs["tail_rank"].append(tasks.compute_ranking(t_pred, pos_t, t_mask).cpu())
        recs["head_rank"].append(tasks.compute_ranking(h_pred, pos_h, h_mask).cpu())
        recs["tail_negatives"].append(t_mask.sum(-1).cpu())
        recs["head_negatives"].append(h_mask.sum(-1).cpu())
        # Equivalent-View Consistency needs the argmax over the semantic universe
        # only; fresh representation nodes are never legal answers.
        recs["tail_top1"].append(t_pred[:, :num_semantic].argmax(-1).cpu())
        recs["head_top1"].append(h_pred[:, :num_semantic].argmax(-1).cpu())
        if keep_scores:
            scores_t.append(t_pred[:, :num_semantic].float().cpu())
            scores_h.append(h_pred[:, :num_semantic].float().cpu())

    out = {k: torch.cat(v) for k, v in recs.items()}
    if keep_scores:
        out["tail_scores"] = torch.cat(scores_t)
        out["head_scores"] = torch.cat(scores_h)

    # Realign slots to *semantic* questions. Where the rewrite swapped head and
    # tail, the view's tail slot answers the source's head question.
    if flipped is None:
        flipped = torch.zeros(len(target_triples_view), dtype=torch.bool)
    f = flipped[: out["tail_rank"].shape[0]]
    def _sel(a, b):
        return torch.where(f, b, a)
    out["sem_tail_rank"] = _sel(out["tail_rank"], out["head_rank"])
    out["sem_head_rank"] = _sel(out["head_rank"], out["tail_rank"])
    out["sem_tail_top1"] = _sel(out["tail_top1"], out["head_top1"])
    out["sem_head_top1"] = _sel(out["head_top1"], out["tail_top1"])
    if keep_scores:
        fs = f[: out["tail_scores"].shape[0]].unsqueeze(-1)
        out["sem_tail_scores"] = torch.where(fs, out["head_scores"], out["tail_scores"])
        out["sem_head_scores"] = torch.where(fs, out["tail_scores"], out["head_scores"])
    return out


def ranking_metrics(ranks: torch.Tensor) -> dict:
    r = ranks.float()
    return {
        "mrr": float((1.0 / r).mean()),
        "hits@1": float((r <= 1).float().mean()),
        "hits@3": float((r <= 3).float().mean()),
        "hits@10": float((r <= 10).float().mean()),
        "mr": float(r.mean()),
        "n": int(r.numel()),
    }
