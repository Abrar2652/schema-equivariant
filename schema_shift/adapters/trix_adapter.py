"""TRIX (Zhang et al., LoG 2024) as a third message-passing backbone.

ULTRA-derived: same ``Data`` conventions and ``model(data, batch)`` interface; its
relation encoder needs ``data.relation_adj`` (four interaction subgraphs) built
by ``trix.tasks.build_relation_graph``. The shared sm_75-unsafe rspmm kernel is
swapped for the chunked implementation at import. Pretrained on FB15k-237,
WN18RR and CoDExMedium: WN18RR is therefore *not* zero-shot for TRIX.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[2]
_TRIX = ROOT / "third_party" / "trix"
if str(_TRIX / "src") not in sys.path:
    sys.path.insert(0, str(_TRIX / "src"))

from schema_shift.core.kg import KG  # noqa: E402
from schema_shift.adapters.rspmm_chunked import patch_rspmm_module  # noqa: E402

TRIX_CKPT = _TRIX / "entity_prediction.pth"


def build_trix(ckpt: str | Path = TRIX_CKPT, device=None):
    import trix.rspmm.rspmm as R
    patch_rspmm_module(R)
    from trix.models_entity import TRIX
    common = dict(message_func="distmult", aggregate_func="sum", short_cut=True, layer_norm=True)
    m = TRIX(rel_model_cfg=dict(input_dim=32, hidden_dims=[32] * 3, **common),
             entity_model_1_cfg=dict(input_dim=32, hidden_dims=[32] * 2, **common),
             entity_model_2_cfg=dict(input_dim=32, hidden_dims=[32] * 4, **common))
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    m.load_state_dict(state["model"])
    return m.to(device).eval()


def kg_to_trix_data(kg: KG, target_triples: torch.Tensor) -> Data:
    from trix import tasks
    h, r, t = kg.triples[:, 0], kg.triples[:, 1], kg.triples[:, 2]
    base = torch.stack([h, t], dim=0)
    data = Data(edge_index=torch.cat([base, base.flip(0)], dim=1),
                edge_type=torch.cat([r, r + kg.num_relations]),
                num_nodes=kg.num_nodes,
                target_edge_index=torch.stack([target_triples[:, 0], target_triples[:, 2]], dim=0),
                target_edge_type=target_triples[:, 1],
                num_relations=kg.num_relations * 2)
    data.device = data.edge_index.device  # the builders read graph.device; PyG Data has none
    return tasks.build_relation_graph(data)
