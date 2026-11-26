"""Cross-view consistency metrics (EVC, PDD, rank correlation).

All of these compare a rewritten view against the original view *for the same
semantic query*, which is only meaningful because every view is evaluated on an
identical query set over an identical semantic candidate universe.
"""

from __future__ import annotations

import torch


def equivalent_view_consistency(top1_a: torch.Tensor, top1_b: torch.Tensor) -> float:
    """Fraction of queries whose top-1 semantic answer is unchanged."""
    return float((top1_a == top1_b).float().mean())


def prediction_distribution_drift(scores_a: torch.Tensor, scores_b: torch.Tensor,
                                  temperature: float = 1.0) -> float:
    """Mean Jensen-Shannon divergence between aligned answer distributions (nats)."""
    p = torch.softmax(scores_a / temperature, dim=-1)
    q = torch.softmax(scores_b / temperature, dim=-1)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = (p * ((p + eps).log() - (m + eps).log())).sum(-1)
    kl_qm = (q * ((q + eps).log() - (m + eps).log())).sum(-1)
    return float((0.5 * (kl_pm + kl_qm)).mean())


def rank_agreement(rank_a: torch.Tensor, rank_b: torch.Tensor) -> dict:
    a, b = rank_a.float(), rank_b.float()
    ra, rb = 1.0 / a, 1.0 / b
    return {
        "mean_delta_rr": float((rb - ra).mean()),
        "frac_worse": float((b > a).float().mean()),
        "frac_better": float((b < a).float().mean()),
        "frac_same": float((b == a).float().mean()),
    }


def paired_bootstrap_ci(rank_a: torch.Tensor, rank_b: torch.Tensor,
                        n_boot: int = 10000, seed: int = 0) -> dict:
    """Bootstrap CI for the paired MRR difference (view B minus view A)."""
    g = torch.Generator(); g.manual_seed(seed)
    ra, rb = 1.0 / rank_a.float(), 1.0 / rank_b.float()
    n = ra.numel()
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    diffs = (rb[idx].mean(-1) - ra[idx].mean(-1))
    lo, hi = torch.quantile(diffs, torch.tensor([0.025, 0.975]))
    return {"delta_mrr": float((rb.mean() - ra.mean())),
            "ci_low": float(lo), "ci_high": float(hi),
            "p_no_change": float((diffs.sign() != (rb.mean() - ra.mean()).sign()).float().mean())}


def normalised_consistency_deficit(evc_view: float, evc_null: float) -> float:
    """Fraction of a model's *achievable* answer consistency destroyed by a rewrite.

    EVC is not comparable across a deterministic and a stochastic model. ULTRA
    re-scoring the same graph gives EVC exactly 1.000, so its null is 1. FLOCK
    samples random walks, so re-scoring the same graph already gives EVC 0.476 --
    reading its 0.410 as "worse than ULTRA's 0.231 is good" would be backwards.

    Normalising by each model's own null puts them on one scale:

        NCD = (EVC_null - EVC_view) / EVC_null

    0 means the rewrite costs nothing the model could have kept; 1 means it
    destroys all of it. On CoDExSmall reification: ULTRA 0.77, FLOCK 0.14.
    """
    if evc_null <= 0:
        return float("nan")
    return (evc_null - evc_view) / evc_null
