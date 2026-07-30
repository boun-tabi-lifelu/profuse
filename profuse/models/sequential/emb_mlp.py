from __future__ import annotations
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict, is_dataclass
import json
import logging
from collections.abc import Mapping

import torch.nn as nn
from hydra.utils import instantiate

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.prediction_heads.classifier import (
    FunctionPredictionHead,
    FunctionHeadConfig,
    normalize_function_head_config,
)
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchAnnotationOutput, BatchProteinEmbeddingOutput
from profuse.models.encoders.base import PrecomputedProteinEncoder

from profuse.features.featurizer import (
    ProteinFeaturizer,
    ProteinFeaturizerConfig,
)


logger = logging.getLogger(__name__)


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
    head: FunctionHeadConfig = field(
        default_factory=lambda: FunctionHeadConfig(
            output_dim=1,
            hidden_dims=[512],
            dropout=0.1,
        )
    )
    featuriser: Optional[ProteinFeaturizerConfig] = None
    task_transform: Optional[nn.Module] = None
    aspect: Optional[str] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "encoder_dim": self.encoder_dim,
            "source_name": self.source_name,
            "head": self.head,
            "featuriser": self.featuriser,
            "task_transform": self.task_transform,
            "aspect": self.aspect,
            "label2id": self.label2id,
            "id2label": self.id2label,
        }


# ==============================
# Beginner Preset (optional)
# ==============================
@dataclass
class EmbeddingMLPPresetConfig:
    encoder_dim: int = 1280
    source_name: str = "hf"
    head_hidden: List[int] = field(default_factory=lambda: [512])
    head_dropout: float = 0.1
    num_classes: int = 1
    # featuriser is important here: you usually want a precomputed_cfg set
    featuriser: Optional[ProteinFeaturizerConfig] = None
    task_transform: Optional[nn.Module] = None
    aspect: Optional[str] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None

def build_embedding_mlp(cfg: EmbeddingMLPPresetConfig) -> "EmbeddingMLP":
    """
    Beginner-friendly builder that wraps a full EmbeddingMLPConfig internally.
    """
    cfg.label2id = (
        json.load(open(cfg.label2id))
        if isinstance(cfg.label2id, str)
        else cfg.label2id
    )
    cfg.id2label = (
        json.load(open(cfg.id2label))
        if isinstance(cfg.id2label, str)
        else cfg.id2label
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
        aspect=cfg.aspect,
        label2id=cfg.label2id,
        id2label=cfg.id2label,
    )
    return EmbeddingMLP.from_config(full)


@register_model("embedding_mlp")
class EmbeddingMLP(HubBaseModel):
    """
    MLP classifier over *precomputed* protein-level ESM embeddings.

    Expected pipeline:
      ProteinFeaturizer(precomputed_cfg=...) → BatchProteinInput with
      precomputed embeddings → PrecomputedProteinEncoder(feature_key="esm1b_hf")
      → (protein-level embedding) → MLP head.
    """

    def __init__(
        self,
        encoder_dim: int = 1280,
        source_name: str = "hf",
        head: Union[FunctionHeadConfig, FunctionPredictionHead, Dict[str, Any], None] = None,
        featuriser: Optional[Union[ProteinFeaturizer, ProteinFeaturizerConfig, Dict[str, Any]]] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
        ):
        if label2id is not None and isinstance(label2id, str) and label2id.endswith(".json"):
            label2id = json.load(open(label2id, "r"))
        elif isinstance(label2id, Mapping):
            label2id = dict(label2id)

        if id2label is not None and isinstance(id2label, str) and id2label.endswith(".json"):
            id2label = json.load(open(id2label, "r"))
        elif isinstance(id2label, Mapping):
            id2label = dict(id2label)

        inferred_output_dim = None
        if label2id:
            inferred_output_dim = len(label2id)
        elif id2label:
            inferred_output_dim = len(id2label)

        if isinstance(head, Mapping):
            if (
                head.get("_target_")
                == "profuse.models.prediction_heads.classifier.FunctionPredictionHead"
                and head.get("input_dim", None) in (None, "", "auto")
            ):
                logger.warning(
                    "EmbeddingMLP received a raw FunctionPredictionHead config with "
                    "input_dim=%r. EmbeddingMLP will infer the head input dimension at "
                    "construction time; keep recursive Hydra instantiation disabled for "
                    "this model config.",
                    head.get("input_dim", None),
                )

        head_cfg = normalize_function_head_config(
            head,
            default_output_dim=inferred_output_dim or 1,
            default_hidden_dims=[512],
            default_dropout=0.1,
        )
        if head_cfg["output_dim"] is None:
            raise ValueError(
                "EmbeddingMLP requires head.output_dim or a non-empty label2id/id2label mapping."
            )

        # Build featuriser (optional but usually provided with precomputed_cfg)
        if featuriser is None:
            # You *could* leave it None and rely on upstream to attach embeddings manually.
            feat_module = None
        else:
            if isinstance(featuriser, ProteinFeaturizer):
                feat_module = featuriser
            elif is_dataclass(featuriser):
                feat_module = ProteinFeaturizer(cfg=featuriser)  # type: ignore[arg-type]
            elif isinstance(featuriser, Mapping):
                if "_target_" in featuriser:
                    instantiated = instantiate(featuriser)
                    if isinstance(instantiated, ProteinFeaturizer):
                        feat_module = instantiated
                    elif is_dataclass(instantiated):
                        feat_module = ProteinFeaturizer(cfg=instantiated)  # type: ignore[arg-type]
                    else:
                        raise TypeError(
                            f"Unsupported instantiated featuriser type: {type(instantiated)}"
                        )
                else:
                    feat_cfg = ProteinFeaturizerConfig(**dict(featuriser))
                    feat_module = ProteinFeaturizer(cfg=feat_cfg)
            else:
                raise TypeError(f"Unsupported featuriser type: {type(featuriser)}")

        # Encoder reads precomputed embeddings from source_name
        encoder = PrecomputedProteinEncoder(
            feature_key=source_name,
            source_name=source_name,
            output_dim=encoder_dim,
        )

        # Determine head input dimension:
        # if encoder has output_dim attribute, use it; otherwise fallback to encoder_dim
        head_in = getattr(encoder, "output_dim", None) or encoder_dim

        prediction_head = FunctionPredictionHead(
            input_dim=head_in,
            output_dim=head_cfg["output_dim"],
            hidden_dims=head_cfg["hidden_dims"],
            dropout=head_cfg["dropout"],
            activation=head_cfg["activation"],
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
        self.label2id = label2id
        self.id2label = id2label

        # caches for serialization
        self._config_cache: Optional[EmbeddingMLPConfig] = None
        self._init_kwargs: Dict[str, Any] = {
            "encoder_dim": encoder_dim,
            "source_name": source_name,
            "head": head_cfg,
            "featuriser": (
                feat_module.cfg if isinstance(feat_module, ProteinFeaturizer) else None
            ),
            "task_transform": task_transform.__class__.__name__ if task_transform is not None else None,
            "aspect": aspect,
            "label2id": self.label2id,
            "id2label": self.id2label,
        }

    # --------------------------
    # Builders
    # --------------------------
    @classmethod
    def from_config(cls, cfg: EmbeddingMLPConfig) -> "EmbeddingMLP":
        # if label2id is a path to JSON, load it
        if cfg.label2id is not None and isinstance(cfg.label2id, str):
            with open(cfg.label2id, "r") as f:
                cfg.label2id = json.load(f)

        # if id2label is a path to JSON, load it
        if cfg.id2label is not None and isinstance(cfg.id2label, str):
            with open(cfg.id2label, "r") as f:
                cfg.id2label = json.load(f)

        model = cls(
            encoder_dim=cfg.encoder_dim,
            source_name=cfg.source_name,
            head=cfg.head,
            featuriser=cfg.featuriser,
            task_transform=cfg.task_transform,
            aspect=cfg.aspect,
            label2id=cfg.label2id,
            id2label=cfg.id2label,
        )
        model._config_cache = cfg
        return model

    # --------------------------
    # Serialization (HubBaseModel API)
    # --------------------------
    def to_config_dict(self) -> Dict[str, Any]:
        base = {
            "model_key": getattr(self, "model_key", "protein_embedding_mlp"),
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
                        "label2id": c.label2id,
                        "id2label": c.id2label,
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
                    "label2id": self.label2id,
                    "id2label": self.id2label,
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
                label2id=em.get("label2id"),
                id2label=em.get("id2label"),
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
                label2id=em.get("label2id"),
                id2label=em.get("id2label"),
            )

        raise ValueError(f"Unsupported config kind: {kind}")


@register_model("protein_embedding_mlp")
class ProteinEmbeddingMLP(EmbeddingMLP):
    """Component-named alias for pooled protein embeddings followed by an MLP."""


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
