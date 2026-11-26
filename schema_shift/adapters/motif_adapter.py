"""MOTIF (Huang et al., ICML 2025) as a second message-passing backbone.

MOTIF is an ULTRA-derived codebase: same ``Data`` conventions (inverse-augmented
edges, ``num_relations = 2R``), same ``model(data, batch)`` scoring interface, and
the same CUDA rspmm kernel that fails on sm_75, which is swapped for the chunked
implementation at import. The relation encoder is an HCNet over a relation
*hypergraph* that the model builds itself from ``data``.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[2]
_MOTIF = ROOT / "third_party" / "motif"
if str(_MOTIF) not in sys.path:
    sys.path.insert(0, str(_MOTIF))

from schema_shift.core.kg import KG  # noqa: E402
from schema_shift.adapters.rspmm_chunked import patch_rspmm_module  # noqa: E402

MOTIF_CKPT = _MOTIF / "ckpts" / "motif_3g.pth"


def build_motif(ckpt: str | Path = MOTIF_CKPT, device=None, use_triton: bool = True):
    import motif.rspmm.rspmm as R
    patch_rspmm_module(R)
    from motif.models import MOTIF
    rel = dict(input_dim=64, hidden_dims=[64] * 6, short_cut=True, use_triton=use_triton, aggregate_func="sum")
    ent = dict(input_dim=64, hidden_dims=[64] * 6, message_func="distmult", aggregate_func="sum",
               short_cut=True, layer_norm=True, use_triton=use_triton)
    m = MOTIF(rel_model_cfg=rel, entity_model_cfg=ent)
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    m.load_state_dict(state["model"])
    return m.to(device).eval()


def kg_to_motif_data(kg: KG, target_triples: torch.Tensor) -> Data:
    from motif import tasks
    h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
    base = torch.stack([h, t], dim=0)
    data = Data(edge_index=torch.cat([base, base.flip(0)], dim=1),
                edge_type=torch.cat([r, r + kg.num_relations]),
                num_nodes=kg.num_nodes,
                target_edge_index=torch.stack([target_triples[:, 0], target_triples[:, 2]], dim=0),
                target_edge_type=target_triples[:, 1],
                num_relations=kg.num_relations * 2)
    data.device = data.edge_index.device  # the builders read graph.device; PyG Data has none
    return tasks.build_relation_hypergraph(data)
