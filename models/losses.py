"""Training objectives for schema-equivariant reasoning.

Every term is independently toggleable, because the point of the experiment is to
find out which of them is actually doing the work -- the audit's amended spine
puts the augmentation baseline (QA loss on rewritten views, nothing else) before
any consistency term precisely so that "our method is just data augmentation"
gets answered with a number.

The alignment is cheap because of how the views are built. In the context-only
design the query relation stays a plain edge type in every view and the semantic
entity ids are stable, so the *same* candidate list (one positive plus K sampled
negatives) is valid in every view and the score vectors are directly comparable
without any mapping.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def qa_loss(pred: torch.Tensor, adversarial_temperature: float = 1.0) -> torch.Tensor:
    """ULTRA's own objective: adversarially weighted BCE, positive in column 0."""
    target = torch.zeros_like(pred)
    target[:, 0] = 1
    loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    w = torch.ones_like(pred)
    if adversarial_temperature > 0:
        with torch.no_grad():
            w[:, 1:] = F.softmax(pred[:, 1:] / adversarial_temperature, dim=-1)
    else:
        w[:, 1:] = 1.0 / max(pred.shape[1] - 1, 1)
    return ((loss * w).sum(-1) / w.sum(-1)).mean()


def _js(p_logits: torch.Tensor, q_logits: torch.Tensor, temperature: float = 1.0,
        reduce: bool = True) -> torch.Tensor:
    p = torch.softmax(p_logits / temperature, dim=-1)
    q = torch.softmax(q_logits / temperature, dim=-1)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl = lambda a: (a * ((a + eps).log() - (m + eps).log())).sum(-1)  # noqa: E731
    d = 0.5 * (kl(p) + kl(q))
    return d.mean() if reduce else d


def prediction_consistency_loss(pred_a: torch.Tensor, pred_b: torch.Tensor,
                                temperature: float = 1.0) -> torch.Tensor:
    """Answer distributions must agree across answer-preserving views.

    Symmetric by construction (Jensen-Shannon), so neither view is privileged as
    the teacher -- schema invariance is a statement about the equivalence class,
    not about the original encoding being correct.
    """
    return _js(pred_a, pred_b, temperature)


def semantic_negative_loss(pred_anchor: torch.Tensor, pred_equivalent: torch.Tensor,
                           pred_corrupted: torch.Tensor, margin: float = 0.1,
                           temperature: float = 1.0) -> torch.Tensor:
    """Stay *sensitive* to rewrites that change meaning.

    Without this the consistency term is trivially minimised by a model that
    ignores structure altogether, and it is fair to say the invariance is
    collapse rather than understanding. The margin asks that a meaning-changing
    rewrite be measurably further from the anchor than an answer-preserving one:

        JS(anchor, corrupted) >= JS(anchor, equivalent) + margin
    """
    d_pos = _js(pred_anchor, pred_equivalent, temperature, reduce=False)
    d_neg = _js(pred_anchor, pred_corrupted, temperature, reduce=False)
    return F.relu(margin + d_pos - d_neg).mean()


def representation_consistency_loss(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    """Cosine alignment of query-conditioned states. Never used alone -- it is
    minimised by a constant representation, which is why the negative term exists."""
    a = F.normalize(z_a.flatten(1), dim=-1)
    b = F.normalize(z_b.flatten(1), dim=-1)
    return (1.0 - (a * b).sum(-1)).mean()


def combined(pred_by_view: dict[str, torch.Tensor],
             weights: dict[str, float],
             anchor: str = "original",
             corrupted: str | None = None,
             temperature: float = 1.0,
             adversarial_temperature: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Assemble the objective from whichever terms are switched on.

    ``pred_by_view`` maps a view name to its (B, 1+K) score matrix over the same
    candidates. ``weights`` keys: ``qa``, ``qa_views``, ``pred``, ``neg``.
    """
    parts: dict[str, float] = {}
    total = torch.zeros((), device=pred_by_view[anchor].device)

    if weights.get("qa", 0):
        l = qa_loss(pred_by_view[anchor], adversarial_temperature)
        total = total + weights["qa"] * l
        parts["qa"] = float(l)

    # plain augmentation: the same QA loss on the rewritten views, no alignment
    if weights.get("qa_views", 0):
        others = [v for v in pred_by_view if v not in (anchor, corrupted)]
        if others:
            l = sum(qa_loss(pred_by_view[v], adversarial_temperature) for v in others) / len(others)
            total = total + weights["qa_views"] * l
            parts["qa_views"] = float(l)

    if weights.get("pred", 0):
        others = [v for v in pred_by_view if v not in (anchor, corrupted)]
        if others:
            l = sum(prediction_consistency_loss(pred_by_view[anchor], pred_by_view[v], temperature)
                    for v in others) / len(others)
            total = total + weights["pred"] * l
            parts["pred"] = float(l)

    if weights.get("neg", 0) and corrupted is not None and corrupted in pred_by_view:
        others = [v for v in pred_by_view if v not in (anchor, corrupted)]
        if others:
            l = sum(semantic_negative_loss(pred_by_view[anchor], pred_by_view[v],
                                           pred_by_view[corrupted], temperature=temperature)
                    for v in others) / len(others)
            total = total + weights["neg"] * l
            parts["neg"] = float(l)

    parts["total"] = float(total)
    return total, parts
