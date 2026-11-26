"""Diagnostic ULTRA variants used to isolate *why* a rewrite moves predictions.

These are interventions on the released architecture, not proposed methods.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ULTRA = Path(__file__).resolve().parents[2] / "third_party" / "ultra"
if str(_ULTRA) not in sys.path:
    sys.path.insert(0, str(_ULTRA))

from ultra.models import Ultra  # noqa: E402


class UltraConsistentQueryRelation(Ultra):
    """ULTRA with the relation encoder conditioned on the *converted* relation.

    Stock ``Ultra.forward`` seeds ``RelNBFNet`` at ``batch[:, 0, 2]``, i.e. the
    relation as written in the batch, but ``EntityNBFNet`` first rewrites head
    prediction ``p(h | t, r)`` into tail prediction ``p(t' | h', r^-1)`` and then
    reads the query embedding at ``r^-1``. So for a head query the relation graph
    is seeded at ``r`` while the query vector is read at ``r^-1``.

    That asymmetry is invisible on a fixed graph, but it means the answer to one
    semantic question depends on which direction the KG happens to store the
    relation in -- exactly the schema dependence we are studying. This variant
    seeds at the same relation that is read, making head and tail queries
    symmetric.
    """

    def forward(self, data, batch):
        h_index, _, r_index = batch.unbind(-1)
        is_tail_query = (h_index == h_index[:, [0]]).all(dim=-1)
        num_direct = data.num_relations // 2
        r0 = r_index[:, 0]
        query_rels = torch.where(is_tail_query, r0, r0 + num_direct)
        relation_representations = self.relation_model(data.relation_graph, query=query_rels)
        return self.entity_model(data, relation_representations, batch)


class UltraTiedInteractions(Ultra):
    """ULTRA with the four fundamental interaction embeddings tied pairwise.

    Kept only as a negative control: the relation-interaction graph is preserved
    *without* a type swap under inversion (measured), so tying hh/tt and ht/th is
    not the fix -- it only destroys trained parameters.
    """

    @torch.no_grad()
    def tie(self) -> int:
        n = 0
        for layer in self.relation_model.layers:
            w = layer.relation.weight.data
            w[0] = w[1] = 0.5 * (w[0] + w[1])
            w[2] = w[3] = 0.5 * (w[2] + w[3])
            n += 1
        return n
