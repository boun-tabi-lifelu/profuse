from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Union
from dataclasses import dataclass, field, asdict, is_dataclass

import json
import torch.nn as nn

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.prediction_heads.classifier import (
    FunctionPredictionHead,
    FunctionHeadConfig,
    normalize_function_head_config,
)
from profuse.models.pooling.base import ReducePooling, ReducePoolingConfig
from profuse.models.schema.inputs import ProteinInput, BatchProteinInput
from profuse.models.schema.outputs import (
    BatchProteinEmbeddingOutput,
    BatchAnnotationOutput,
)

from profuse.models.encoders.sequence.esm import ESMProteinEncoder, ESMEncoderConfig
from profuse.features.featurizer import (
    ProteinFeaturizer,
    ProteinFeaturizerConfig,
    SequenceConfig,
)


# ==============================
# DI-style detailed config
# ==============================
@dataclass
class ESMMLPConfig:
    protein_encoder: ESMEncoderConfig = field(
        default_factory=lambda: ESMEncoderConfig(
            path="~/.cache/profuse/esm",
            model="ESM-2-8M",
            finetune=False,
            layers=None,  # layers=None -> last layer
        )
    )
    pooling: ReducePoolingConfig = field(
        default_factory=lambda: ReducePoolingConfig("mean")
    )  # "mean" | "max"
    head: FunctionHeadConfig = field(
        default_factory=lambda: FunctionHeadConfig(
            output_dim=1,
            hidden_dims=[512],
            dropout=0.1,
        )
    )
    # if layers is a list, set layer_merge: "concat" | "mean"
    layer_merge: str = "concat"
    featuriser: Optional[nn.Module] = None
    task_transform: Optional[nn.Module] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None
    aspect: Optional[str] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "protein_encoder": self.protein_encoder,
            "pooling": self.pooling,
            "head": self.head,
            "layer_merge": self.layer_merge,
            "featuriser": self.featuriser,
            "task_transform": self.task_transform,
            "label2id": self.label2id,
            "id2label": self.id2label,
            "aspect": self.aspect,
        }


# ==============================
# Beginner Preset
# ==============================
@dataclass
class ESMMLPPresetConfig:
    esm_model: str = "ESM-2-8M"
    layers: Optional[List[int]] = None  # e.g., [33,34,35] or None for last
    layer_merge: str = "concat"  # "concat" or "mean"
    pooling: str = "mean"
    head_hidden: List[int] = field(default_factory=lambda: [512])
    head_dropout: float = 0.1
    finetune: bool = False
    num_classes: int = 1
    featuriser: Optional[nn.Module] = None
    task_transform: Optional[nn.Module] = None
    # can be a dict or a JSON path
    label2id: Optional[Dict[str, int] | str] = None
    id2label: Optional[Dict[int, str]] = None
    aspect: Optional[str] = None


def build_esm_mlp(
    cfg: ESMMLPPresetConfig,
    head_cfg: Optional[Dict[str, Any]] = None,
) -> "ESMMLP":
    if isinstance(head_cfg, dict):
        if "hidden_dims" in head_cfg and head_cfg["hidden_dims"] is not None:
            cfg.head_hidden = list(head_cfg["hidden_dims"])
        if "dropout" in head_cfg and head_cfg["dropout"] is not None:
            cfg.head_dropout = float(head_cfg["dropout"])

    # allow label2id to be a JSON path
    if isinstance(cfg.label2id, str):
        with open(cfg.label2id, "r") as f:
            cfg.label2id = json.load(f)

    full = ESMMLPConfig(
        protein_encoder=ESMEncoderConfig(
            model=cfg.esm_model, layers=cfg.layers, finetune=cfg.finetune
        ),
        pooling=ReducePoolingConfig(cfg.pooling),
        head=FunctionHeadConfig(
            output_dim=cfg.num_classes,
            hidden_dims=cfg.head_hidden,
            dropout=cfg.head_dropout,
        ),
        layer_merge=cfg.layer_merge,
        featuriser=cfg.featuriser,
        task_transform=cfg.task_transform,
        label2id=cfg.label2id,
        id2label=cfg.id2label,
        aspect=cfg.aspect,
    )
    return ESMMLP.from_config(full)


class ESMMLP(HubBaseModel):
    """
    ESM encoder → (optionally merge multiple layers) → ReducePooling over residues → MLP head.
    - Supports layers=None (last layer) or a list of layer IDs.
    - layer_merge: "concat" (default) or "mean" across layers.
    """

    def __init__(
        self,
        protein_encoder: Union[ESMEncoderConfig, Dict[str, Any], None] = None,
        pooling: Union[ReducePoolingConfig, Dict[str, Any], None] = None,
        head: Union[FunctionHeadConfig, FunctionPredictionHead, Dict[str, Any], None] = None,
        layer_merge: str = "concat",
        featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
    ):
        # Normalize configs -----------------------
        if protein_encoder is None:
            protein_encoder = ESMEncoderConfig(model="ESM-2-8M", finetune=False, layers=None)
        if is_dataclass(protein_encoder):
            protein_encoder = asdict(protein_encoder)

        if pooling is None:
            pooling = ReducePoolingConfig(kind="mean")
        if is_dataclass(pooling):
            pooling = asdict(pooling)

        head_cfg = normalize_function_head_config(
            head,
            default_output_dim=1,
            default_hidden_dims=[512],
            default_dropout=0.1,
        )

        # Default featuriser (sequence one-hot) if none provided
        if featuriser is None:
            featuriser = ProteinFeaturizer(
                cfg=ProteinFeaturizerConfig(
                    mode="sequence",
                    seq_cfg=SequenceConfig(
                        amino_acid_one_hot=True, use_positional_encoding=False
                    ),
                )
            )

        # Build encoder and pooling ----------------
        enc = ESMProteinEncoder(**protein_encoder)
        pool = ReducePooling(**pooling)

        # Determine head input_dim:
        # - If single layer: enc.output_dim
        # - If multiple layers and layer_merge == "concat": enc.output_dim * n_layers
        # - If multiple layers and layer_merge == "mean": enc.output_dim
        self._layers = protein_encoder.get("layers", None)
        self._layer_merge = layer_merge
        if self._layers is None or (
            isinstance(self._layers, Sequence) and len(self._layers) == 1
        ):
            head_in = enc.output_dim
            n_layers = 1
        else:
            n_layers = len(self._layers)
            head_in = enc.output_dim * n_layers if layer_merge == "concat" else enc.output_dim

        pred_head = FunctionPredictionHead(
            input_dim=head_in,
            output_dim=head_cfg["output_dim"],
            hidden_dims=head_cfg["hidden_dims"],
            dropout=head_cfg["dropout"],
            activation=head_cfg["activation"],
        )

        super().__init__(
            protein_encoder=enc,
            pooling=pool,
            fusion=None,
            heads=pred_head,
            go_encoder=None,
            featuriser=featuriser,
            task_transform=task_transform,
        )

        self.aspect = aspect
        if label2id is not None:
            if isinstance(label2id, str):
                label2id = json.load(open(label2id))
        self.label2id = label2id
        self._config_cache: Optional[ESMMLPConfig] = None

        # cache a minimal DI snapshot (JSON-serializable)
        self._init_kwargs: Dict[str, Any] = {
            "protein_encoder": protein_encoder,
            "pooling": pooling,
            "head": head_cfg,
            "layer_merge": layer_merge,
            # we intentionally store featuriser/task_transform only by name here
            "featuriser": featuriser.__class__.__name__,
            "task_transform": (
                task_transform.__class__.__name__ if task_transform is not None else None
            ),
            "aspect": aspect,
            "label2id": label2id,
            "id2label": id2label,
        }

    # ---- Builders ----
    @classmethod
    def from_config(cls, cfg: ESMMLPConfig) -> "ESMMLP":
        # if label2id is a path to JSON, load it
        if cfg.label2id is not None and isinstance(cfg.label2id, str):
            with open(cfg.label2id, "r") as f:
                cfg.label2id = json.load(f)

        model = cls(
            protein_encoder=cfg.protein_encoder,
            pooling=cfg.pooling,
            head=cfg.head,
            layer_merge=cfg.layer_merge,
            featuriser=cfg.featuriser,
            task_transform=cfg.task_transform,
            aspect=cfg.aspect,
            label2id=cfg.label2id,
            id2label=cfg.id2label,
            
        )
        model._config_cache = cfg
        return model

    # ---- Serialization ----
    def to_config_dict(self) -> Dict[str, Any]:
        """
        Return a JSON-serializable config dict.

        No OmegaConf types here; this must be safe for `json.dump`.
        """
        base: Dict[str, Any] = {
            "model_key": getattr(self, "model_key", "protein_sequence_transformer_mlp"),
            "schema_version": 1,
        }

        # Preferred path: we were built from an ESMMLPConfig
        if self._config_cache is not None:
            c = self._config_cache
            base.update(
                {
                    "kind": "generic",
                    "esm_mlp_config": {
                        "protein_encoder": asdict(c.protein_encoder),
                        "pooling": asdict(c.pooling),
                        "head": asdict(c.head),
                        "layer_merge": c.layer_merge,
                        "featuriser": (
                            c.featuriser.__class__.__name__
                            if c.featuriser is not None
                            else None
                        ),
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

        # Fallback: use DI-style snapshot from _init_kwargs
        base.update(
            {
                "kind": "di",
                "di": {
                    # these are plain dicts from __init__ normalization
                    "protein_encoder": self._init_kwargs.get("protein_encoder"),
                    "pooling": self._init_kwargs.get("pooling"),
                    "head": self._init_kwargs.get("head"),
                    "layer_merge": self._init_kwargs.get("layer_merge", "concat"),
                    "aspect": self._init_kwargs.get("aspect"),
                    "label2id": self._init_kwargs.get("label2id"),
                    "id2label": self._init_kwargs.get("id2label"),
                    # we could include featuriser/task_transform names if needed
                },
            }
        )
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "ESMMLP":
        kind = cfg.get("kind")

        # ----- Generic (round-trip from ESMMLPConfig) -----
        if kind == "generic":
            em = cfg["esm_mlp_config"]
            return cls.from_config(
                ESMMLPConfig(
                    protein_encoder=ESMEncoderConfig(**em["protein_encoder"]),
                    pooling=ReducePoolingConfig(**em["pooling"]),
                    head=FunctionHeadConfig(**em["head"]),
                    layer_merge=em.get("layer_merge", "concat"),
                    aspect=em.get("aspect"),
                    label2id=em.get("label2id"),
                    id2label=em.get("id2label"),
                )
            )

        # ----- DI-style minimal reconstruction -----
        if kind == "di":
            em = cfg["di"]
            return cls(
                protein_encoder=em.get("protein_encoder", {}),
                pooling=em.get("pooling", {}),
                head=em.get("head", {}),
                layer_merge=em.get("layer_merge", "concat"),
                aspect=em.get("aspect"),
                label2id=em.get("label2id"),
                id2label=em.get("id2label"),
            )

        raise ValueError(f"Unsupported config kind: {kind}")


@register_model("protein_sequence_transformer_mlp")
class ProteinSequenceTransformerMLP(ESMMLP):
    """Component-named alias for sequence-transformer embeddings followed by an MLP."""


if __name__ == "__main__":
    # 2 classes, concat last 3 layers, mean pool over residues
    preset = ESMMLPPresetConfig(
        esm_model="ESM-2-8M",
        layers=None,  # None → last layer only; e.g. [3,4,5] to pick layers
        layer_merge="concat",
        pooling="mean",
        head_hidden=[512],
        head_dropout=0.1,
        finetune=False,
        num_classes=2,
    )
    model = build_esm_mlp(preset)

    batch = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    out = model(batch)
    print("scores:", out)  # → (2, 2)

    # round-trip through config dict
    model2 = ESMMLP.from_config_dict(model.to_config_dict())
    out2 = model2(batch)
    print("scores2:", out2)  # → (2, 2)

    model.push_to_hub("gokceuludogan/test-esm-mlp", private=True)
