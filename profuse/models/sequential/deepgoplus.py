from profuse.models.base_model import BaseModel
from profuse.models.hub import register_model, ProfuseHubMixin
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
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
    protein_encoder: ProteinCNNEncoderConfig = ProteinCNNEncoderConfig()
    head: FunctionHeadConfig = FunctionHeadConfig(output_dim=1)
    featuriser: ProteinFeaturizerConfig = ProteinFeaturizerConfig(mode="sequence", seq_cfg=SequenceConfig()) # aa one-hot encoding
    task_transform: Optional[Dict[str, Any]] = None
    label_map: Optional[Dict[str, int]] = None
    aspect: Optional[str] = None  # e.g. "MF", "BP", "CC"

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "protein_encoder": self.protein_encoder,
            "head": self.head,
            "featurizer": self.featurizer,
            "task_transform": self.task_transform,
            "label_map": self.label_map,
            "aspect": self.aspect,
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
    head_hidden: List[int] = field(default_factory=lambda: [100, 100])
    dropout: float = 0.0
    num_classes: int = 1
    label_map: Optional[Dict[str, int]] = None
    aspect: Optional[str] = None
    device: Optional[str] = None

    @property
    def kernel_sizes(self) -> List[int]:
        # derive kernel sizes from min/max/step
        return list(range(self.min_kernel, self.max_kernel + 1, self.step))


def build_deepgoplus(cfg: DeepGOPlusPresetConfig) -> "DeepGOPlus":
    """
    Beginner-friendly builder that wraps a full DeepGOPlusConfig internally.
    """
    cfg.label_map = json.load(open(cfg.label_map)) if isinstance(cfg.label_map, str) else cfg.label_map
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
            device=cfg.device, 
            seq_cfg=SequenceConfig(
                amino_acid_one_hot=True,
                use_positional_encoding=False,
            ),
        ),
        label_map=cfg.label_map,
        aspect=cfg.aspect,
    )
    return DeepGOPlus.from_config(full)


# ==============================
# Model Definition
# ==============================
@register_model("deepgoplus")
class DeepGOPlus(BaseModel, ProfuseHubMixin):
    """
    DeepGOPlus: Multi-kernel 1D CNN protein encoder + classification head.
    """

    def __init__(
        self,
        protein_encoder: Union[ProteinCNNEncoderConfig, Dict[str, Any], None] = None,
        head: Union[FunctionHeadConfig, Dict[str, Any], None] = None,
        featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label_map: Optional[Dict[str, int]] = None,
    ):
        if protein_encoder is None:
            protein_encoder = ProteinCNNEncoderConfig()
        if is_dataclass(protein_encoder):
            protein_encoder = asdict(protein_encoder)
        if head is None:
            head = FunctionHeadConfig(output_dim=1)
        if is_dataclass(head):
            head = asdict(head)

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
            output_dim=head["output_dim"],
            hidden_dims=head.get("hidden_dims", [100, 100]),
            dropout=head.get("dropout", 0.0),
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

        # if label_map is file, load json, else use it
        if label_map is not None and isinstance(label_map, str) and label_map.endswith(".json"):
            self.label_map = json.load(open(label_map))
        else:
            self.label_map = label_map
        self._config_cache: Optional[DeepGOPlusConfig] = None

    # --------------------------
    # Builders
    # --------------------------
    @classmethod
    def from_config(cls, cfg: DeepGOPlusConfig) -> "DeepGOPlus":
        # if label_map is a path to JSON, load it
        if cfg.label_map is not None:
            if isinstance(cfg.label_map, str):
                with open(cfg.label_map, "r") as f:
                    cfg.label_map = json.load(f)
        model = cls(
            protein_encoder=cfg.protein_encoder,
            head=cfg.head,
            featuriser=None if cfg.featuriser is None else cfg.featuriser,
            task_transform=None if cfg.task_transform is None else cfg.task_transform,
            aspect=cfg.aspect,
            label_map=cfg.label_map,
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
                    "label_map": cfg.label_map,
                },
            })
            return base

        # fallback DI snapshot
        base.update({
            "kind": "di",
            "di": {
                "protein_encoder": self.protein_encoder.get_config() if hasattr(self.protein_encoder, "get_config") else {},
                "head": {
                    "type": "FunctionPredictionHead",
                    "input_dim": getattr(self.heads, "input_dim", None),
                    "output_dim": getattr(self.heads, "output_dim", None),
                    "hidden_dims": getattr(self.heads, "hidden_dims", None),
                    "dropout": getattr(self.heads, "dropout", None),
                },
                "aspect": self.aspect,
                "label_map": self.label_map,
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
                    label_map=dgp.get("label_map"),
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
                label_map=dgp.get("label_map"),
            )
            return model

        raise ValueError(f"Unsupported config kind: {kind}")

    
if __name__ == "__main__":
    # Example usage
    model = DeepGOPlus(
        protein_encoder=ProteinCNNEncoderConfig(),
        head=FunctionHeadConfig(output_dim=2, hidden_dims=[100, 100], dropout=0.1),
        aspect="BP",
        label_map={"GO:0008150": 0, "GO:0003674": 1},
    )
    print(model.to_config_dict())
    protein_input = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    annotations = model(protein_input)
    print(annotations.logits.shape)
