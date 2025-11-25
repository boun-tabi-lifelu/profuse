from __future__ import annotations
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict, is_dataclass
import json

import torch.nn as nn

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.prediction_heads.classifier import (
    FunctionPredictionHead,
    FunctionHeadConfig,
)
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchAnnotationOutput, BatchProteinEmbeddingOutput
from profuse.models.encoders.base import PrecomputedProteinEncoder

from profuse.features.featurizer import (
    ProteinFeaturizer,
    ProteinFeaturizerConfig,
)


# ==============================
# DI-style detailed config
# ==============================
@dataclass
class EmbeddingMLPConfig:
    """
    Config for a model that assumes *precomputed* protein-level embeddings.

    - encoder_dim: dimension of the embedding (e.g. 1280 for esm1b)
    - source_name: name used by PrecomputedProteinEncoder to look up embeddings
    """
    encoder_dim: int = 1280
    source_name: str = "hf"  # points to your precomputed source
    head: FunctionHeadConfig = FunctionHeadConfig(
        output_dim=1,
        hidden_dims=[512, 512],
        dropout=0.1,
    )
    featuriser: Optional[ProteinFeaturizerConfig] = None
    task_transform: Optional[nn.Module] = None
    label_map: Optional[Dict[str, int]] = None
    aspect: Optional[str] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "encoder_dim": self.encoder_dim,
            "source_name": self.source_name,
            "head": self.head,
            "featuriser": self.featuriser,
            "task_transform": self.task_transform,
            "label_map": self.label_map,
            "aspect": self.aspect,
        }


# ==============================
# Beginner Preset (optional)
# ==============================
@dataclass
class EmbeddingMLPPresetConfig:
    encoder_dim: int = 1280
    source_name: str = "hf"
    head_hidden: List[int] = field(default_factory=lambda: [512, 512])
    head_dropout: float = 0.1
    num_classes: int = 1
    # featuriser is important here: you usually want a precomputed_cfg set
    featuriser: Optional[ProteinFeaturizerConfig] = None
    task_transform: Optional[nn.Module] = None
    label_map: Optional[Dict[str, int]] = None
    aspect: Optional[str] = None


def build_embedding_mlp(cfg: EmbeddingMLPPresetConfig) -> "EmbeddingMLP":
    """
    Beginner-friendly builder that wraps a full EmbeddingMLPConfig internally.
    """
    # If label_map is a path, load JSON
    cfg.label_map = (
        json.load(open(cfg.label_map))
        if isinstance(cfg.label_map, str)
        else cfg.label_map
    )

    full = EmbeddingMLPConfig(
        encoder_dim=cfg.encoder_dim,
        source_name=cfg.source_name,
        head=FunctionHeadConfig(
            output_dim=cfg.num_classes,
            hidden_dims=cfg.head_hidden,
            dropout=cfg.head_dropout,
        ),
        featuriser=cfg.featuriser,
        task_transform=cfg.task_transform,
        label_map=cfg.label_map,
        aspect=cfg.aspect,
    )
    return EmbeddingMLP.from_config(full)


# ==============================
# Model Definition
# ==============================
@register_model("embedding_mlp")
class EmbeddingMLP(HubBaseModel):
    """
    MLP classifier over *precomputed* protein-level ESM embeddings.

    Expected pipeline:
      ProteinFeaturizer(precomputed_cfg=...) → BatchProteinInput with
      precomputed embeddings → PrecomputedProteinEncoder(source_name="esm1b_hf")
      → (protein-level embedding) → MLP head.
    """

    def __init__(
        self,
        encoder_dim: int = 1280,
        source_name: str = "hf",
        head: Union[FunctionHeadConfig, Dict[str, Any], None] = None,
        featuriser: Optional[Union[ProteinFeaturizer, ProteinFeaturizerConfig, Dict[str, Any]]] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label_map: Optional[Dict[str, int]] = None,
    ):
        # Normalize head config
        if head is None:
            head = FunctionHeadConfig(
                output_dim=1,
                hidden_dims=[512, 512],
                dropout=0.1,
            )
        if is_dataclass(head):
            head = asdict(head)

        # Build featuriser (optional but usually provided with precomputed_cfg)
        if featuriser is None:
            # You *could* leave it None and rely on upstream to attach embeddings manually.
            feat_module = None
        else:
            if isinstance(featuriser, ProteinFeaturizer):
                feat_module = featuriser
            elif is_dataclass(featuriser):
                feat_module = ProteinFeaturizer(cfg=featuriser)  # type: ignore[arg-type]
            elif isinstance(featuriser, dict):
                feat_cfg = ProteinFeaturizerConfig(**featuriser)
                feat_module = ProteinFeaturizer(cfg=feat_cfg)
            else:
                raise TypeError(f"Unsupported featuriser type: {type(featuriser)}")

        # Encoder reads precomputed embeddings from source_name
        encoder = PrecomputedProteinEncoder(source_name=source_name)

        # Determine head input dimension:
        # if encoder has output_dim attribute, use it; otherwise fallback to encoder_dim
        head_in = getattr(encoder, "output_dim", encoder_dim)

        prediction_head = FunctionPredictionHead(
            input_dim=head_in,
            output_dim=head["output_dim"],
            hidden_dims=head.get("hidden_dims", [512, 512]),
            dropout=head.get("dropout", 0.1),
        )

        # Precomputed embeddings are already protein-level → no pooling needed
        super().__init__(
            protein_encoder=encoder,
            pooling=None,             # crucial: embeddings are already protein-level
            fusion=None,
            heads=prediction_head,
            go_encoder=None,
            featuriser=feat_module,
            task_transform=task_transform,
        )

        self.aspect = aspect

        # label_map can be a path or dict
        if label_map is not None and isinstance(label_map, str) and label_map.endswith(".json"):
            self.label_map = json.load(open(label_map))
        else:
            self.label_map = label_map

        # caches for serialization
        self._config_cache: Optional[EmbeddingMLPConfig] = None
        self._init_kwargs: Dict[str, Any] = {
            "encoder_dim": encoder_dim,
            "source_name": source_name,
            "head": head,
            "featuriser": (
                feat_module.cfg if isinstance(feat_module, ProteinFeaturizer) else None
            ),
            "task_transform": task_transform.__class__.__name__ if task_transform is not None else None,
            "aspect": aspect,
            "label_map": self.label_map,
        }

    # --------------------------
    # Builders
    # --------------------------
    @classmethod
    def from_config(cls, cfg: EmbeddingMLPConfig) -> "EmbeddingMLP":
        # if label_map is a path to JSON, load it
        if cfg.label_map is not None and isinstance(cfg.label_map, str):
            with open(cfg.label_map, "r") as f:
                cfg.label_map = json.load(f)

        model = cls(
            encoder_dim=cfg.encoder_dim,
            source_name=cfg.source_name,
            head=cfg.head,
            featuriser=cfg.featuriser,
            task_transform=cfg.task_transform,
            aspect=cfg.aspect,
            label_map=cfg.label_map,
        )
        model._config_cache = cfg
        return model

    # --------------------------
    # Serialization (HubBaseModel API)
    # --------------------------
    def to_config_dict(self) -> Dict[str, Any]:
        base = {
            "model_key": getattr(self, "model_key", "esm_embedding_mlp"),
            "schema_version": 1,
        }

        if self._config_cache is not None:
            c = self._config_cache
            base.update(
                {
                    "kind": "generic",
                    "esm_embedding_mlp_config": {
                        "encoder_dim": c.encoder_dim,
                        "source_name": c.source_name,
                        "head": asdict(c.head),
                        "featuriser": (
                            asdict(c.featuriser)
                            if (c.featuriser is not None and is_dataclass(c.featuriser))
                            else None
                        ),
                        # task_transform may not be trivially serializable; keep name only
                        "task_transform": (
                            c.task_transform.__class__.__name__
                            if c.task_transform is not None
                            else None
                        ),
                        "aspect": c.aspect,
                        "label_map": c.label_map,
                    },
                }
            )
            return base

        # Fallback DI snapshot (less detailed)
        base.update(
            {
                "kind": "di",
                "di": {
                    "encoder_dim": getattr(self, "_init_kwargs", {}).get("encoder_dim", None),
                    "source_name": getattr(self, "_init_kwargs", {}).get("source_name", None),
                    "head": getattr(self, "_init_kwargs", {}).get("head", None),
                    "aspect": self.aspect,
                    "label_map": self.label_map,
                },
            }
        )
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "EmbeddingMLP":
        kind = cfg.get("kind")
        if kind == "generic":
            em = cfg["esm_embedding_mlp_config"]
            featuriser_cfg = em.get("featuriser")
            if featuriser_cfg is not None:
                featuriser_cfg = ProteinFeaturizerConfig(**featuriser_cfg)

            return cls(
                encoder_dim=em.get("encoder_dim", 1280),
                source_name=em.get("source_name", "esm1b_hf"),
                head=FunctionHeadConfig(**em["head"]),
                featuriser=featuriser_cfg,
                task_transform=None,  # not reconstructing arbitrary modules here
                aspect=em.get("aspect"),
                label_map=em.get("label_map"),
            )

        if kind == "di":
            em = cfg["di"]
            return cls(
                encoder_dim=em.get("encoder_dim", 1280),
                source_name=em.get("source_name", "esm1b_hf"),
                head=em.get("head", None),
                featuriser=None,
                task_transform=None,
                aspect=em.get("aspect"),
                label_map=em.get("label_map"),
            )

        raise ValueError(f"Unsupported config kind: {kind}")


if __name__ == "__main__":
    # Minimal smoke test (without actual precomputed embeddings)
    preset = EmbeddingMLPPresetConfig(
        encoder_dim=1280,
        source_name="esm1b_hf",
        head_hidden=[512, 512],
        head_dropout=0.1,
        num_classes=2,
    )
    model = build_embedding_mlp(preset)

    batch = BatchProteinInput(sequences=["MALWMRLLPLLALLALWGPDPAAA"])
    out: BatchAnnotationOutput = model(batch)  # will fail at runtime unless precomputed features exist
    print("logits:", out.logits.shape)
