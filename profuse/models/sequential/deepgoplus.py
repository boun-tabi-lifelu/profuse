from profuse.models.hub import register_model, HubBaseModel
from profuse.models.prediction_heads.classifier import (
    FunctionHeadConfig,
    FunctionPredictionHead,
    normalize_function_head_config,
)
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict
from profuse.models.schema.inputs import ProteinInput, BatchProteinInput
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput, BatchAnnotationOutput
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoder, ProteinCNNEncoderConfig
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.features.featurizer import ProteinFeaturizer, ProteinFeaturizerConfig, SequenceConfig

from torch import nn
from dataclasses import is_dataclass

import json
# ==============================
# DI-style detailed config
# ==============================
@dataclass
class DeepGOPlusConfig:
    protein_encoder: ProteinCNNEncoderConfig = field(default_factory=ProteinCNNEncoderConfig)
    head: FunctionHeadConfig = field(
        default_factory=lambda: FunctionHeadConfig(output_dim=1, hidden_dims=[1], dropout=0.0)
    )
    featuriser: ProteinFeaturizerConfig = field(
        default_factory=lambda: ProteinFeaturizerConfig(
            mode="sequence",
            seq_cfg=SequenceConfig(),
        )
    )  # aa one-hot encoding
    task_transform: Optional[Dict[str, Any]] = None
    aspect: Optional[str] = None  # e.g. "MF", "BP", "CC"
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "protein_encoder": self.protein_encoder,
            "head": self.head,
            "featurizer": self.featurizer,
            "task_transform": self.task_transform,
            "aspect": self.aspect,
            "label2id": self.label2id,
            "id2label": self.id2label,
        }


# ==============================
# Beginner Preset (simplified config)
# ==============================
@dataclass
class DeepGOPlusPresetConfig:
    in_channels: int = 23
    nb_filters: int = 512
    min_kernel: int = 8
    max_kernel: int = 128
    step: int = 8
    activation: str = "relu"
    head_hidden: List[int] = field(default_factory=list)
    dropout: float = 0.0
    num_classes: int = 1
    aspect: Optional[str] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None
    device: Optional[str] = None

    @property
    def kernel_sizes(self) -> List[int]:
        # derive kernel sizes from min/max/step
        return list(range(self.min_kernel, self.max_kernel + 1, self.step))


def build_deepgoplus(
    cfg: DeepGOPlusPresetConfig,
    head_cfg: Optional[Dict[str, Any]] = None,
) -> "DeepGOPlus":
    """
    Beginner-friendly builder that wraps a full DeepGOPlusConfig internally.
    """
    if isinstance(head_cfg, dict):
        if "hidden_dims" in head_cfg and head_cfg["hidden_dims"] is not None:
            cfg.head_hidden = list(head_cfg["hidden_dims"])
        if "dropout" in head_cfg and head_cfg["dropout"] is not None:
            cfg.dropout = float(head_cfg["dropout"])
    if not cfg.head_hidden:
        cfg.head_hidden = [cfg.num_classes]

    cfg.label2id = json.load(open(cfg.label2id)) if isinstance(cfg.label2id, str) else cfg.label2id
    full = DeepGOPlusConfig(
        protein_encoder=ProteinCNNEncoderConfig(
            in_channels=cfg.in_channels,
            nb_filters=cfg.nb_filters,
            kernel_sizes=cfg.kernel_sizes,
            min_kernel=cfg.min_kernel,
            max_kernel=cfg.max_kernel,
            step=cfg.step,
            activation=cfg.activation,
        ),
        head=FunctionHeadConfig(
            output_dim=cfg.num_classes,
            hidden_dims=cfg.head_hidden,
            dropout=cfg.dropout,
        ),
        featuriser=ProteinFeaturizerConfig(
            mode="sequence",
            seq_cfg=SequenceConfig(
                amino_acid_one_hot=True,
                use_positional_encoding=False,
            ),
        ),
        label2id=cfg.label2id,
        id2label=cfg.id2label,
        task_transform=None,
        aspect=cfg.aspect,
    )
    return DeepGOPlus.from_config(full)


# ==============================
# Model Definition
# ==============================
@register_model("deepgoplus")
class DeepGOPlus(HubBaseModel):
    """
    DeepGOPlus: Multi-kernel 1D CNN protein encoder + classification head.
    """

    def __init__(
        self,
        protein_encoder: Union[ProteinCNNEncoderConfig, Dict[str, Any], None] = None,
        head: Union[FunctionHeadConfig, FunctionPredictionHead, Dict[str, Any], None] = None,
        featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
    ):
        if protein_encoder is None:
            protein_encoder = ProteinCNNEncoderConfig()
        if is_dataclass(protein_encoder):
            protein_encoder = asdict(protein_encoder)
        head_cfg = normalize_function_head_config(
            head,
            default_output_dim=1,
            default_hidden_dims=[1],
            default_dropout=0.0,
        )

        if featuriser is None:
            default_seq_cfg = SequenceConfig(
                amino_acid_one_hot=True,
                use_positional_encoding=False,
            )
            default_feat_cfg = ProteinFeaturizerConfig(
                mode="sequence",
                seq_cfg=default_seq_cfg,
            )
            featuriser = ProteinFeaturizer(cfg=default_feat_cfg)
        else: 
            if is_dataclass(featuriser):
                # e.g. a ProteinFeaturizerConfig dataclass
                featuriser = ProteinFeaturizer(cfg=featuriser)
            elif isinstance(featuriser, dict):
                # e.g. hydra-constructed dict
                feat_cfg = ProteinFeaturizerConfig(**featuriser)
                featuriser = ProteinFeaturizer(cfg=feat_cfg)

        protein_encoder = ProteinCNNEncoder.from_config(protein_encoder)
        prediction_head = FunctionPredictionHead(
            input_dim=protein_encoder.output_dim,
            output_dim=head_cfg["output_dim"],
            hidden_dims=head_cfg["hidden_dims"],
            dropout=head_cfg["dropout"],
            activation=head_cfg["activation"],
        )

        super().__init__(
            protein_encoder=protein_encoder,
            pooling=None,
            fusion=None,
            heads=prediction_head,
            go_encoder=None,
            featuriser=featuriser,
            task_transform=task_transform,
        )

        self.aspect = aspect

        # set label2id / id2label if provided or load from json
        if label2id is not None and isinstance(label2id, str) and label2id.endswith(".json"):
            self.label2id = json.load(open(label2id))
        else:
            self.label2id = label2id
        if id2label is not None and isinstance(id2label, str) and id2label.endswith(".json"):
            self.id2label = json.load(open(id2label))
        else:
            self.id2label = id2label

        self._config_cache: Optional[DeepGOPlusConfig] = None

    # --------------------------
    # Builders
    # --------------------------
    @classmethod
    def from_config(cls, cfg: DeepGOPlusConfig) -> "DeepGOPlus":

        if cfg.label2id is not None:
            if isinstance(cfg.label2id, str):
                with open(cfg.label2id, "r") as f:
                    cfg.label2id = json.load(f)
        if cfg.id2label is not None:
            if isinstance(cfg.id2label, str):
                with open(cfg.id2label, "r") as f:
                    cfg.id2label = json.load(f)

        model = cls(
            protein_encoder=cfg.protein_encoder,
            head=cfg.head,
            featuriser=None if cfg.featuriser is None else cfg.featuriser,
            task_transform=None if cfg.task_transform is None else cfg.task_transform,
            aspect=cfg.aspect,
            label2id=cfg.label2id,
            id2label=cfg.id2label,
        )
        model._config_cache = cfg
        return model

    # --------------------------
    # Serialization
    # --------------------------
    def to_config_dict(self) -> Dict[str, Any]:
        base = {"model_key": getattr(self, "model_key", "deepgoplus"), "schema_version": 1}
        if self._config_cache is not None:
            cfg = self._config_cache
            base.update({
                "kind": "generic",
                "deepgoplus_config": {
                    "protein_encoder": asdict(cfg.protein_encoder),
                    "head": asdict(cfg.head),
                    "task_transform": cfg.task_transform,
                    "aspect": cfg.aspect,
                   "label2id": cfg.label2id,
                   "id2label": cfg.id2label,
                },
            })
            return base

        # fallback DI snapshot
        head = self.heads[0]
        head_cfg = head.get_config() if hasattr(head, "get_config") else {}
        base.update({
            "kind": "di",
            "di": {
                "protein_encoder": self.protein_encoder.get_config() if hasattr(self.protein_encoder, "get_config") else {},
                "head": {
                    "type": "FunctionPredictionHead",
                    "input_dim": head_cfg.get("input_dim"),
                    "output_dim": head_cfg.get("output_dim"),
                    "hidden_dims": head_cfg.get("hidden_dims"),
                    "dropout": head_cfg.get("dropout"),
                },
                "aspect": self.aspect,
                "label2id": self.label2id,
                "id2label": self.id2label,
            },
        })
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "DeepGOPlus":
        kind = cfg.get("kind")
        if kind == "generic":
            dgp = cfg["deepgoplus_config"]
            model = cls.from_config(
                DeepGOPlusConfig(
                    protein_encoder=ProteinCNNEncoderConfig(**dgp["protein_encoder"]),
                    head=FunctionHeadConfig(**dgp["head"]),
                    featuriser=ProteinFeaturizerConfig(**dgp["featuriser"]) if "featuriser" in dgp else None,
                    task_transform=dgp.get("task_transform"),
                    aspect=dgp.get("aspect"),
                    label2id=dgp.get("label2id"),
                    id2label=dgp.get("id2label"),
                )
            )
            return model

        if kind == "di":
            dgp = cfg["di"]
            protein_encoder = dgp.get("protein_encoder", {})
            head = dgp.get("head", {})
            featuriser = dgp.get("featuriser", {})
    
            model = cls(
                protein_encoder=protein_encoder,
                head=head,
                featuriser=featuriser,
                task_transform=dgp.get("task_transform"),
                aspect=dgp.get("aspect"),
                label2id=dgp.get("label2id"),
                id2label=dgp.get("id2label"),
            )
            return model

        raise ValueError(f"Unsupported config kind: {kind}")

    
if __name__ == "__main__":
    # Example usage
    model = DeepGOPlus(
        protein_encoder=ProteinCNNEncoderConfig(),
        head=FunctionHeadConfig(output_dim=2, hidden_dims=[2], dropout=0.0),
        aspect="BP",
        label2id={"GO:0008150": 0, "GO:0003674": 1},
    )
    print(model.to_config_dict())
    protein_input = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    annotations = model(protein_input)
    print(annotations.logits.shape)
