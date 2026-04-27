from dataclasses import dataclass, field, asdict, is_dataclass
from typing import Any, Dict, List, Optional, Union

import torch.nn as nn

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.pooling.base import ReducePooling, ReducePoolingConfig
from profuse.models.prediction_heads.classifier import (
    FunctionHeadConfig,
    FunctionPredictionHead,
    normalize_function_head_config,
)
from profuse.models.encoders.structure.gnn import GNNEncoder, GNNEncoderConfig

# -----------------------------
# DI-style full configuration
# -----------------------------
@dataclass
class ProteinStructureGNNConfig:
    protein_encoder: GNNEncoderConfig = field(default_factory=GNNEncoderConfig)
    pooling: ReducePoolingConfig = field(default_factory=lambda: ReducePoolingConfig("sum"))
    head: FunctionHeadConfig = field(
        default_factory=lambda: FunctionHeadConfig(output_dim=1, hidden_dims=[512], dropout=0.3)
    )

    # optional extras
    featuriser: Optional[Dict[str, Any]] = None
    task_transform: Optional[Dict[str, Any]] = None
    ontology: Optional[str] = None
    label_map: Optional[Dict[str, int]] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "protein_encoder": self.protein_encoder,
            "pooling": self.pooling,
            "head": self.head,
            "featuriser": self.featuriser,
            "task_transform": self.task_transform,
            "ontology": self.ontology,
            "label_map": self.label_map,
        }

# -----------------------------
# Beginner preset
# -----------------------------
@dataclass
class ProteinStructureGNNPresetConfig:
    gnn_kind: str = "GAT"
    hidden: List[int] = field(default_factory=lambda: [64, 128])
    activations: List[str] = field(default_factory=lambda: ["elu", "elu"])
    heads: Optional[int] = 4
    dropout: float = 0.30
    pool: str = "sum"
    head_hidden: List[int] = field(default_factory=lambda: [512])
    head_dropout: float = 0.30
    num_classes: int = 1
    label_map: Optional[Dict[str, int]] = None
    ontology: Optional[str] = None

def build_protein_structure_gnn(
    cfg: ProteinStructureGNNPresetConfig,
) -> "ProteinStructureGNN":
    dcfg = ProteinStructureGNNConfig(
        protein_encoder=GNNEncoderConfig(
            model_name=cfg.gnn_kind,
            layer_types=[cfg.gnn_kind] * max(1, len(cfg.hidden)),
            n_hid=cfg.hidden,
            activations=cfg.activations,
            dropout=cfg.dropout,
            heads=cfg.heads,
            return_concat=True,
            source_tag=f"protein_structure_gnn.{cfg.gnn_kind.lower()}",
        ),
        pooling=ReducePoolingConfig(cfg.pool),
        head=FunctionHeadConfig(
            output_dim=cfg.num_classes,
            hidden_dims=cfg.head_hidden,
            dropout=cfg.head_dropout,
        ),
        ontology=cfg.ontology,
        label_map=cfg.label_map,
    )
    return ProteinStructureGNN.from_config(dcfg)

# -----------------------------
# Model
# -----------------------------
@register_model("protein_structure_gnn")
class ProteinStructureGNN(HubBaseModel):
    """
    Protein structure GNN encoder (residue-level) -> ReducePooling -> MLP head.
    Expects PyG Batch in BatchProteinInput.features with (x, edge_index, batch[, edge_weight/edge_attr]).
    """

    def __init__(
        self,
        protein_encoder: Union[GNNEncoderConfig, Dict[str, Any], None] = None,
        pooling: Union[ReducePoolingConfig, ReducePooling, None] = None,
        head: Union[FunctionHeadConfig, FunctionPredictionHead, Dict[str, Any], None] = None,
        featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        ontology: Optional[str] = None,
        label_map: Optional[Dict[str, int]] = None,
    ):
        # ---- protein encoder (GNN) ----
        if protein_encoder is None:
            protein_encoder = GNNEncoderConfig()
        if is_dataclass(protein_encoder):
            protein_encoder = protein_encoder.to_kwargs()
        gnn = GNNEncoder(**protein_encoder)
        # compute head input_dim from GNN concat vs last
        head_in = sum(protein_encoder["n_hid"]) if protein_encoder.get("return_concat", True) else protein_encoder["n_hid"][-1]

        # ---- pooling ----
        if pooling is None:
            pooling_mod = ReducePooling("sum")
        elif isinstance(pooling, ReducePoolingConfig):
            pooling_mod = ReducePooling(**pooling.to_kwargs())
        elif isinstance(pooling, ReducePooling):
            pooling_mod = pooling
        else:
            raise TypeError("pooling must be ReducePooling or ReducePoolingConfig")

        # ---- head ----
        head_cfg = normalize_function_head_config(
            head,
            default_output_dim=1,
            default_hidden_dims=[512],
            default_dropout=0.3,
        )
        pred_head = FunctionPredictionHead(
            input_dim=head_in,
            output_dim=head_cfg["output_dim"],
            hidden_dims=head_cfg["hidden_dims"],
            dropout=head_cfg["dropout"],
            activation=head_cfg["activation"],
        )

        super().__init__(
            protein_encoder=gnn,
            pooling=pooling_mod,
            fusion=None,
            heads=pred_head,
            go_encoder=None,
            featuriser=featuriser,      # pass through if you provide one
            task_transform=task_transform,
        )
        self.ontology = ontology
        self.label_map = label_map
        self._config_cache: Optional[ProteinStructureGNNConfig] = None

    # -------- builders --------
    @classmethod
    def from_config(cls, cfg: ProteinStructureGNNConfig) -> "ProteinStructureGNN":
        m = cls(
            protein_encoder=cfg.protein_encoder,
            pooling=cfg.pooling,
            head=cfg.head,
            featuriser=None if cfg.featuriser is None else cfg.featuriser,
            task_transform=None if cfg.task_transform is None else cfg.task_transform,
            ontology=cfg.ontology,
            label_map=cfg.label_map,
        )
        m._config_cache = cfg
        return m

    # -------- serialization --------
    def to_config_dict(self) -> Dict[str, Any]:
        base = {"model_key": getattr(self, "model_key", "protein_structure_gnn"), "schema_version": 1}
        if self._config_cache is not None:
            c = self._config_cache
            base.update({
                "kind": "generic",
                "protein_structure_gnn_config": {
                    "protein_encoder": c.protein_encoder.asdict(),
                    "pooling": asdict(c.pooling),
                    "head": asdict(c.head),
                    "featuriser": c.featuriser,
                    "task_transform": c.task_transform,
                    "ontology": c.ontology,
                    "label_map": c.label_map,
                }
            })
            return base
        # DI fallback
        h = self.heads[0]
        h_cfg = h.get_config() if hasattr(h, "get_config") else {}
        base.update({
            "kind": "di",
            "di": {
                "protein_encoder": {"note": "Recreate from code / not serialized here"},
                "pooling": {"reduce_fn": getattr(self.pooling, "reduce_fn", "sum")},
                "head": {
                    "type": "FunctionPredictionHead",
                    "input_dim": h_cfg.get("input_dim"),
                    "output_dim": h_cfg.get("output_dim"),
                    "hidden_dims": h_cfg.get("hidden_dims"),
                    "dropout": h_cfg.get("dropout"),
                },
                "ontology": self.ontology,
                "label_map": self.label_map,
            }
        })
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "ProteinStructureGNN":
        kind = cfg.get("kind")
        if kind == "generic":
            d = cfg["protein_structure_gnn_config"]
            return cls(
                protein_encoder=GNNEncoderConfig(**d["protein_encoder"]),
                pooling=ReducePoolingConfig(**d["pooling"]),
                head=FunctionHeadConfig(**d["head"]),
                featuriser=d.get("featuriser"),
                task_transform=d.get("task_transform"),
                ontology=d.get("ontology"),
                label_map=d.get("label_map"),
            )
        if kind == "di":
            d = cfg["di"]
            return cls(
                protein_encoder=d.get("protein_encoder"),
                pooling=ReducePoolingConfig(d.get("pooling", {}).get("reduce_fn", "sum")),
                head=d.get("head"),
                ontology=d.get("ontology"),
                label_map=d.get("label_map"),
            )
        raise ValueError(f"Unsupported config kind: {kind}")
