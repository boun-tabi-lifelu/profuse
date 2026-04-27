import json
from collections.abc import Mapping
from typing import List, Union, Optional, Dict, Any
from dataclasses import dataclass, field, asdict
import torch.nn as nn
from hydra.utils import instantiate
from profuse.models.hub import register_model, HubBaseModel
from profuse.models.encoders.base import BaseProteinEncoder, BaseGOEncoder
from profuse.models.pooling.base import ReducePooling, ReducePoolingConfig
from profuse.models.prediction_heads.base import BasePredictionHead
from profuse.models.fusion.base import ConcatFusion, BaseFusionConfig
from profuse.models.fusion.mlp_fusion import MLPFusion, MLPFusionConfig
from profuse.models.encoders.sequence.esm import ESMProteinEncoder, ESMEncoderConfig
from profuse.models.prediction_heads.classifier import FunctionPredictionHead, FunctionHeadConfig

PROTEIN_LAYER_FUSION_RESIDUAL_BY_ASPECT = {
    "BPO": True,
    "CCO": False,
    "MFO": False,
}


@dataclass
class ProteinLayerFusionConfig:
    protein_encoder: ESMEncoderConfig = field(
        default_factory=lambda: ESMEncoderConfig(
            path="~/.cache/profuse/esm",
            model="ESM-2-3B",
            layers=[34, 35, 36],
        )
    )
    pooling: ReducePoolingConfig = field(
        default_factory=lambda: ReducePoolingConfig("mean")
    )
    fusion: MLPFusionConfig = field(
        default_factory=lambda: MLPFusionConfig(
            branch_hidden=[2048],
            branch_dropout=0.3,
            branch_activation="gelu",
            shared_weights=False,
            pre_input_norm="bn",
            post_concat_dim=2048,
            add_residual=False,
            residual_dropout=0.1,
            residual_activation="gelu",
            residual_norm="bn",
        )
    )
    head: FunctionHeadConfig = field(
        default_factory=lambda: FunctionHeadConfig(
            output_dim=1,
            hidden_dims=[],
            dropout=0.0,
        )
    )
    go_encoder: Optional[Dict[str, Any]] = None
    task_transform: Optional[Dict[str, Any]] = None
    aspect: Optional[str] = None  # e.g., "MF", "BP", "CC"
    label2id: Optional[Dict[str, int]] = None   
    id2label: Optional[Dict[int, str]] = None


# ==============================
# Beginner Preset (config shortcut)
# ==============================
@dataclass
class ProteinLayerFusionPresetConfig:
    path: str = "~/.cache/profuse/esm"
    esm_model: str = "ESM-2-3B" 
    esm_layers: Optional[List[int]] = field(default_factory=lambda: [34, 35, 36])
    pooling: str = "mean"
    branch_hidden: List[int] = field(default_factory=lambda: [2048])
    branch_dropout: float = 0.3
    branch_activation: str = "gelu"
    shared_weights: bool = False
    pre_input_norm: str = "bn"
    post_concat_dim: int = 2048
    add_residual: Optional[bool] = None
    infer_add_residual_from_aspect: bool = True
    residual_dropout: float = 0.1
    residual_activation: str = "gelu"
    residual_norm: str = "bn"
    head_hidden: List[int] = field(default_factory=list)
    dropout: float = 0.0
    num_classes: Optional[int] = None
    aspect: Optional[str] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None


def make_protein_layer_fusion_config(
    cfg: ProteinLayerFusionPresetConfig,
    head_cfg: Optional[Dict[str, Any]] = None,
    fusion_cfg: Optional[Dict[str, Any]] = None,
) -> ProteinLayerFusionConfig:
    if isinstance(head_cfg, Mapping):
        if "hidden_dims" in head_cfg and head_cfg["hidden_dims"] is not None:
            cfg.head_hidden = list(head_cfg["hidden_dims"])
        if "dropout" in head_cfg and head_cfg["dropout"] is not None:
            cfg.dropout = float(head_cfg["dropout"])

    late_fusion_cfg = fusion_cfg.get("late") if isinstance(fusion_cfg, Mapping) else None
    if isinstance(late_fusion_cfg, Mapping):
        if "branch_hidden" in late_fusion_cfg and late_fusion_cfg["branch_hidden"] is not None:
            cfg.branch_hidden = list(late_fusion_cfg["branch_hidden"])
        if "branch_dropout" in late_fusion_cfg and late_fusion_cfg["branch_dropout"] is not None:
            cfg.branch_dropout = float(late_fusion_cfg["branch_dropout"])
        if "branch_activation" in late_fusion_cfg and late_fusion_cfg["branch_activation"] is not None:
            cfg.branch_activation = str(late_fusion_cfg["branch_activation"])
        if "shared_weights" in late_fusion_cfg and late_fusion_cfg["shared_weights"] is not None:
            cfg.shared_weights = bool(late_fusion_cfg["shared_weights"])
        if "pre_input_norm" in late_fusion_cfg and late_fusion_cfg["pre_input_norm"] is not None:
            cfg.pre_input_norm = str(late_fusion_cfg["pre_input_norm"])
        if "post_concat_dim" in late_fusion_cfg and late_fusion_cfg["post_concat_dim"] is not None:
            cfg.post_concat_dim = int(late_fusion_cfg["post_concat_dim"])
        if "add_residual" in late_fusion_cfg and late_fusion_cfg["add_residual"] is not None:
            cfg.add_residual = bool(late_fusion_cfg["add_residual"])
        if "residual_dropout" in late_fusion_cfg and late_fusion_cfg["residual_dropout"] is not None:
            cfg.residual_dropout = float(late_fusion_cfg["residual_dropout"])
        if "residual_activation" in late_fusion_cfg and late_fusion_cfg["residual_activation"] is not None:
            cfg.residual_activation = str(late_fusion_cfg["residual_activation"])
        if "residual_norm" in late_fusion_cfg and late_fusion_cfg["residual_norm"] is not None:
            cfg.residual_norm = str(late_fusion_cfg["residual_norm"])

    cfg.label2id = json.load(open(cfg.label2id)) if isinstance(cfg.label2id, str) else cfg.label2id
    cfg.id2label = json.load(open(cfg.id2label)) if isinstance(cfg.id2label, str) else cfg.id2label

    assert cfg.num_classes is not None or cfg.label2id is not None, "Either num_classes or label2id must be provided."
    assert isinstance(cfg.label2id, dict) or cfg.label2id is None, "label2id must be a dict if provided."

    add_residual = cfg.add_residual
    if add_residual is None and cfg.infer_add_residual_from_aspect:
        add_residual = PROTEIN_LAYER_FUSION_RESIDUAL_BY_ASPECT.get(cfg.aspect or "", False)
    if add_residual is None:
        add_residual = False

    return ProteinLayerFusionConfig(
        protein_encoder=ESMEncoderConfig(
            path=cfg.path,
            model=cfg.esm_model,
            layers=cfg.esm_layers,
        ),
        pooling=ReducePoolingConfig(cfg.pooling),
        fusion=MLPFusionConfig(
            branch_hidden=cfg.branch_hidden,
            branch_dropout=cfg.branch_dropout,
            branch_activation=cfg.branch_activation,
            shared_weights=cfg.shared_weights,
            pre_input_norm=cfg.pre_input_norm,
            post_concat_dim=cfg.post_concat_dim,
            add_residual=add_residual,
            residual_dropout=cfg.residual_dropout,
            residual_activation=cfg.residual_activation,
            residual_norm=cfg.residual_norm,
        ),
        head=FunctionHeadConfig(
            hidden_dims=cfg.head_hidden,
            dropout=cfg.dropout,
            output_dim=len(cfg.label2id) if cfg.label2id else (cfg.num_classes or 1),
        ),
        aspect=cfg.aspect,
        label2id=cfg.label2id,
        id2label=cfg.id2label,
    )


def build_protein_layer_fusion(
    cfg: ProteinLayerFusionPresetConfig,
    head_cfg: Optional[Dict[str, Any]] = None,
    fusion_cfg: Optional[Dict[str, Any]] = None,
) -> "ProteinLayerFusion":
    """
    Beginner-friendly builder that composes a generic ProteinLayerFusionConfig
    and calls ProteinLayerFusion.from_config(). No duplicated logic.
    """
    return ProteinLayerFusion.from_config(
        make_protein_layer_fusion_config(cfg, head_cfg=head_cfg, fusion_cfg=fusion_cfg)
    )

@register_model("protein_layer_fusion")
class ProteinLayerFusion(HubBaseModel):
    """
    Canonical model that supports:
      - Dependency Injection (__init__)
      - Generic structured config (from_config)
      - HF Hub round-trip (to_config_dict / from_config_dict via ProfuseHubMixin)
    """

    # DI constructor (no mutable defaults; use ModuleDict for fusion)
    def __init__(
        self,
        protein_encoder: BaseProteinEncoder,
        heads: Union[BasePredictionHead, List[BasePredictionHead]],
        pooling: Optional[ReducePooling] = None,
        go_encoder: Optional[BaseGOEncoder] = None,
        fusion: Optional[Dict[str, nn.Module]] = None,
        featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
    ):
        if pooling is None:
            pooling = ReducePooling("mean")
        if fusion is None:
            fusion = {"late": MLPFusion()}
        if not isinstance(fusion, nn.ModuleDict):
            fusion = nn.ModuleDict(fusion)

        super().__init__(
            protein_encoder=protein_encoder,
            go_encoder=go_encoder,
            pooling=pooling,
            fusion=fusion,
            heads=heads,
            featuriser=featuriser,
            task_transform=task_transform,
        )
        self.aspect = aspect
        self.label2id = label2id
        self.id2label = id2label
        self._config_cache: Optional[ProteinLayerFusionConfig] = None  # set if built via from_config

    # Generic builder (Hydra-friendly)
    @classmethod
    def from_config(cls, cfg: ProteinLayerFusionConfig) -> "ProteinLayerFusion":
        protein_encoder = ESMProteinEncoder(**cfg.protein_encoder.to_kwargs())
        pooling = ReducePooling(**cfg.pooling.to_kwargs())
        fusion = nn.ModuleDict({"late": MLPFusion(**cfg.fusion.to_kwargs())})
        n_branches = len(cfg.protein_encoder.layers) if cfg.protein_encoder.layers else 1
        per_branch_out = cfg.fusion.branch_hidden[-1]
        concat_dim = per_branch_out * n_branches
        final_dim = concat_dim if cfg.fusion.post_concat_dim is None else cfg.fusion.post_concat_dim

        # if label2id is a path to JSON, load it
        if cfg.label2id is not None:
            if isinstance(cfg.label2id, str):
                with open(cfg.label2id, "r") as f:
                    cfg.label2id = json.load(f)

        # if id2label is a path to JSON, load it
        if cfg.id2label is not None:
            if isinstance(cfg.id2label, str):
                with open(cfg.id2label, "r") as f:
                    cfg.id2label = json.load(f)

        head = FunctionPredictionHead(
            input_dim=final_dim,
            output_dim=cfg.head.output_dim,
            hidden_dims=cfg.head.hidden_dims,
            dropout=cfg.head.dropout,
        )
        model = cls(
            protein_encoder=protein_encoder,
            pooling=pooling,
            fusion=fusion,
            heads=head,
            go_encoder=None if cfg.go_encoder is None else instantiate(cfg.go_encoder),
            task_transform=None,  # wire if/when you expose a factory
            aspect=cfg.aspect,
            label2id=cfg.label2id,
            id2label=cfg.id2label,
        )
        model._config_cache = cfg
        return model

    # ---- HF Hub config round-trip ----
    def to_config_dict(self) -> Dict[str, Any]:
        """
        JSON-serializable config to reconstruct topology. Prefer the structured
        ProteinLayerFusionConfig if available; otherwise, snapshot DI wiring.
        """
        base = {"model_key": getattr(self, "model_key", "protein_layer_fusion"),
                "schema_version": 1}

        if self._config_cache is not None:
            ilc = self._config_cache
            base.update({
                "kind": "generic",
                "protein_layer_fusion_config": {
                    "protein_encoder": asdict(ilc.protein_encoder),
                    "pooling": asdict(ilc.pooling),
                    "fusion": asdict(ilc.fusion),
                    "head": asdict(ilc.head),
                    "go_encoder": ilc.go_encoder,
                    "task_transform": ilc.task_transform,
                    "aspect": ilc.aspect,
                    "label2id": ilc.label2id,
                    "id2label": ilc.id2label,
                },
            })
            return base

        # DI fallback (minimal snapshot)
        pe = getattr(self, "protein_encoder", None)
        pe_cfg = {}
        if isinstance(pe, ESMProteinEncoder):
            pe_cfg = {"type": "esm", "model": getattr(pe, "model", None), "layers": getattr(pe, "layers", None)}

        head = self.heads[0] if isinstance(self.heads, list) else self.heads
        base.update({
            "kind": "di",
            "di": {
                "protein_encoder": pe_cfg,
                "pooling": {"kind": getattr(getattr(self, "pooling", None), "kind", "mean")},
                "fusion": {"late": "ConcatFusion"},
                "head": {
                    "type": "FunctionPredictionHead",
                    "input_dim": getattr(head, "input_dim", None),
                    "output_dim": getattr(head, "output_dim", None),
                    "hidden_dims": getattr(head, "hidden_dims", None),
                    "dropout": getattr(head, "dropout", None),
                },
                "aspect": self.aspect,
                "label2id": self.label2id,
                "id2label": self.id2label,
            },
        })
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "ProteinLayerFusion":

        kind = cfg.get("kind")
        if kind == "generic":
            ilc = cfg["protein_layer_fusion_config"]
            model = cls.from_config(
                ProteinLayerFusionConfig(
                    protein_encoder=ESMEncoderConfig(**ilc["protein_encoder"]),
                    pooling=ReducePoolingConfig(**ilc["pooling"]),
                    fusion=MLPFusionConfig(**ilc["fusion"]),
                    head=FunctionHeadConfig(**ilc["head"]),
                    go_encoder=ilc.get("go_encoder"),
                    task_transform=ilc.get("task_transform"),
                    aspect=ilc.get("aspect"),
                    label2id=ilc.get("label2id"),
                    id2label=ilc.get("id2label"),
                )
            )
            return model

        if kind == "di":
            pe_cfg = cfg["di"]["protein_encoder"]
            protein_encoder = ESMProteinEncoder(model=pe_cfg.get("model"), layers=pe_cfg.get("layers"))
            pooling = ReducePooling(cfg["di"]["pooling"]["kind"])
            fusion = nn.ModuleDict({"late": ConcatFusion()})
            h = cfg["di"]["head"]
            head = FunctionPredictionHead(
                input_dim=h["input_dim"],
                output_dim=h["output_dim"],
                hidden_dims=h["hidden_dims"],
                dropout=h["dropout"],
            )
            model = cls(
                protein_encoder=protein_encoder,
                pooling=pooling,
                fusion=fusion,
                heads=head,
                aspect=cfg["di"].get("aspect"),
                label2id=cfg["di"].get("label2id"),
                id2label=cfg["di"].get("id2label"),
            )
            return model

        raise ValueError(f"Unsupported config kind: {kind}")

if __name__ == "__main__":
    # Simple smoke test
    from profuse.models.encoders.sequence.esm import ESMProteinEncoder
    from profuse.models.pooling.base import ReducePooling
    from profuse.models.fusion.base import ConcatFusion
    from profuse.models.prediction_heads.classifier import FunctionPredictionHead

    # Dummy label map
    id_to_idx = {f"GO:{i:07d}": i for i in range(1, 101)}
    mf_classes = len(id_to_idx)
    model = ProteinLayerFusion(
        protein_encoder=ESMProteinEncoder(model="ESM-2-8M", layers=[3,4,5]),
        heads=FunctionPredictionHead(input_dim=320*3, output_dim=mf_classes, hidden_dims=[512,256], dropout=0.1),
        pooling=ReducePooling("mean"),
        fusion={"late": MLPFusion()},  # will be wrapped into ModuleDict
        aspect="MF",
        label2id={k: v for v, k in id_to_idx.items()},
        id2label=id_to_idx,
    )

    preset = ProteinLayerFusionPresetConfig(esm_model="ESM-2-8M", esm_layers=[3,4,5],
                                     pooling="mean", head_hidden=[512,256], dropout=0.1, label2id=id_to_idx, id2label=id_to_idx)
    model = build_protein_layer_fusion(preset)

    cfg = ProteinLayerFusionConfig(
        protein_encoder=ESMEncoderConfig(model="ESM-2-8M", layers=[3,4,5]),
        head=FunctionHeadConfig(output_dim=mf_classes, hidden_dims=[512,256], dropout=0.1),
        aspect="MF",
    )
    model = ProteinLayerFusion.from_config(cfg)

        # save / push
    #model.save_pretrained("protein-layer-fusion-mfo")
    model.push_to_hub("gokceuludogan/protein-layer-fusion-mfo")

    # load (class discovered via model registry)
    loaded = ProteinLayerFusion.from_pretrained("gokceuludogan/protein-layer-fusion-mfo", save_directory="tmp_interlabel_go")

    # python -m profuse.models.protein_layer_fusion

    # not finetuned; should NOT save backbone
    # enc = ESMProteinEncoder(model="ESM-2-8M", finetune=False)
    # model = ProteinLayerFusion(
    #     protein_encoder=enc,
    #     heads=FunctionPredictionHead(input_dim=enc.output_dim, output_dim=3, hidden_dims=[64]),
    # )
    # model.save_pretrained("tmp_no_backbone")
    # m2 = ProteinLayerFusion.from_pretrained("tmp_no_backbone")  # should load fine

    # # finetuned; SHOULD save backbone + preserve ties
    # enc_f = ESMProteinEncoder(model="ESM-2-8M", finetune=True)
    # model_f = ProteinLayerFusion(
    #     protein_encoder=enc_f,
    #     heads=FunctionPredictionHead(input_dim=enc_f.output_dim, output_dim=3, hidden_dims=[64]),
    # )
    # model_f.save_pretrained("tmp_with_backbone")
    # m3 = ProteinLayerFusion.from_pretrained("tmp_with_backbone")  # should load & keep ties
