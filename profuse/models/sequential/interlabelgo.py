import json
from typing import List, Union, Optional, Dict, Any
from dataclasses import dataclass, field, asdict
import torch.nn as nn
from profuse.models.hub import register_model, HubBaseModel
from profuse.models.encoders.base import BaseProteinEncoder, BaseGOEncoder
from profuse.models.pooling.base import ReducePooling, ReducePoolingConfig
from profuse.models.prediction_heads.base import BasePredictionHead
from profuse.models.fusion.base import ConcatFusion, BaseFusionConfig
from profuse.models.fusion.mlp_fusion import MLPFusion, MLPFusionConfig
from profuse.models.encoders.sequence.esm import ESMProteinEncoder, ESMEncoderConfig
from profuse.models.prediction_heads.classifier import FunctionPredictionHead, FunctionHeadConfig


@dataclass
class InterLabelGOConfig:
    protein_encoder: ESMEncoderConfig = ESMEncoderConfig(path="~/.cache/profuse/esm", model="ESM-2-3B", layers=[34,35,36])
    pooling: ReducePoolingConfig = ReducePoolingConfig("mean")
    fusion: MLPFusionConfig = MLPFusionConfig()             
    head: FunctionHeadConfig = FunctionHeadConfig(output_dim=1)  # override in YAML
    go_encoder: Optional[Dict[str, Any]] = None
    task_transform: Optional[Dict[str, Any]] = None
    aspect: Optional[str] = None  # e.g., "MF", "BP", "CC"
    label2id: Optional[Dict[str, int]] = None   
    id2label: Optional[Dict[int, str]] = None


# ==============================
# Beginner Preset (config shortcut)
# ==============================
@dataclass
class InterLabelGOPresetConfig:
    path: str = "~/.cache/profuse/esm"
    esm_model: str = "ESM-2-3B" 
    esm_layers: Optional[List[int]] = field(default_factory=lambda: [34, 35, 36])
    pooling: str = "mean"
    head_hidden: List[int] = field(default_factory=lambda: [512, 256])
    dropout: float = 0.1
    num_classes: Optional[int] = None
    aspect: Optional[str] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None


def build_interlabelgo(
    cfg: InterLabelGOPresetConfig,
    head_cfg: Optional[Dict[str, Any]] = None,
) -> "InterLabelGOModel":
    """
    Beginner-friendly builder that composes a generic InterLabelConfig
    and calls InterLabelGOModel.from_config(). No duplicated logic.
    """
    if isinstance(head_cfg, dict):
        if "hidden_dims" in head_cfg and head_cfg["hidden_dims"] is not None:
            cfg.head_hidden = list(head_cfg["hidden_dims"])
        if "dropout" in head_cfg and head_cfg["dropout"] is not None:
            cfg.dropout = float(head_cfg["dropout"])

    cfg.label2id = json.load(open(cfg.label2id)) if isinstance(cfg.label2id, str) else cfg.label2id
    cfg.id2label = json.load(open(cfg.id2label)) if isinstance(cfg.id2label, str) else cfg.id2label

    assert cfg.num_classes is not None or cfg.label2id is not None, "Either num_classes or label2id must be provided."
    assert isinstance(cfg.label2id, dict) or cfg.label2id is None, "label2id must be a dict if provided."

    generic = InterLabelGOConfig(
        protein_encoder=ESMEncoderConfig(model=cfg.esm_model, layers=cfg.esm_layers),
        pooling=ReducePoolingConfig(cfg.pooling),
        # TODO: expose fusion params?
        fusion=MLPFusionConfig(), # might be included later
        head=FunctionHeadConfig(hidden_dims=cfg.head_hidden, dropout=cfg.dropout, output_dim=len(cfg.label2id) if cfg.label2id else (cfg.num_classes or 1)),
        label2id=cfg.label2id,
        id2label=cfg.id2label,
    )
    return InterLabelGOModel.from_config(generic)

@register_model("interlabel_go")
class InterLabelGOModel(HubBaseModel):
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
        self._config_cache: Optional[InterLabelGOConfig] = None  # set if built via from_config

    # Generic builder (Hydra-friendly)
    @classmethod
    def from_config(cls, cfg: InterLabelGOConfig) -> "InterLabelGOModel":
        protein_encoder = ESMProteinEncoder(**cfg.protein_encoder.to_kwargs())
        pooling = ReducePooling(**cfg.pooling.to_kwargs())
        fusion = nn.ModuleDict({"late": MLPFusion(**cfg.fusion.to_kwargs())})
        n_branches = len(cfg.protein_encoder.layers)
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
            go_encoder=None if cfg.go_encoder is None else BaseGOEncoder.from_config(cfg.go_encoder),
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
        InterLabelConfig if available; otherwise, snapshot DI wiring.
        """
        base = {"model_key": getattr(self, "model_key", "interlabelgo"),
                "schema_version": 1}

        if self._config_cache is not None:
            ilc = self._config_cache
            base.update({
                "kind": "generic",
                "interlabelgo_config": {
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
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "InterLabelGOModel":

        kind = cfg.get("kind")
        if kind == "generic":
            ilc = cfg["interlabelgo_config"]
            model = cls.from_config(
                InterLabelGOConfig(
                    protein_encoder=ESMEncoderConfig(**ilc["protein_encoder"]),
                    pooling=ReducePoolingConfig(**ilc["pooling"]),
                    fusion=BaseFusionConfig(**ilc["fusion"]),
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
    model = InterLabelGOModel(
        protein_encoder=ESMProteinEncoder(model="ESM-2-8M", layers=[3,4,5]),
        heads=FunctionPredictionHead(input_dim=320*3, output_dim=mf_classes, hidden_dims=[512,256], dropout=0.1),
        pooling=ReducePooling("mean"),
        fusion={"late": MLPFusion()},  # will be wrapped into ModuleDict
        aspect="MF",
        label2id={k: v for v, k in id_to_idx.items()},
        id2label=id_to_idx,
    )

    preset = InterLabelGOPresetConfig(esm_model="ESM-2-8M", esm_layers=[3,4,5],
                                     pooling="mean", head_hidden=[512,256], dropout=0.1, label2id=id_to_idx, id2label=id_to_idx)
    model = build_interlabelgo(preset)

    cfg = InterLabelGOConfig(
        protein_encoder=ESMEncoderConfig(model="ESM-2-8M", layers=[3,4,5]),
        head=FunctionHeadConfig(output_dim=mf_classes, hidden_dims=[512,256], dropout=0.1),
        aspect="MF",
    )
    model = InterLabelGOModel.from_config(cfg)

        # save / push
    #model.save_pretrained("interlabel-go-mfo")
    model.push_to_hub("gokceuludogan/interlabel-go-mfo")

    # load (class discovered via model registry)
    loaded = InterLabelGOModel.from_pretrained("gokceuludogan/interlabel-go-mfo", save_directory="tmp_interlabel_go")

    # python -m profuse.models.interlabelgo

    # not finetuned; should NOT save backbone
    # enc = ESMProteinEncoder(model="ESM-2-8M", finetune=False)
    # model = InterLabelGOModel(
    #     protein_encoder=enc,
    #     heads=FunctionPredictionHead(input_dim=enc.output_dim, output_dim=3, hidden_dims=[64]),
    # )
    # model.save_pretrained("tmp_no_backbone")
    # m2 = InterLabelGOModel.from_pretrained("tmp_no_backbone")  # should load fine

    # # finetuned; SHOULD save backbone + preserve ties
    # enc_f = ESMProteinEncoder(model="ESM-2-8M", finetune=True)
    # model_f = InterLabelGOModel(
    #     protein_encoder=enc_f,
    #     heads=FunctionPredictionHead(input_dim=enc_f.output_dim, output_dim=3, hidden_dims=[64]),
    # )
    # model_f.save_pretrained("tmp_with_backbone")
    # m3 = InterLabelGOModel.from_pretrained("tmp_with_backbone")  # should load & keep ties
