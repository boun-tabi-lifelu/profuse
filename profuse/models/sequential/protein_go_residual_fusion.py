from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Union
import json

import torch
import torch.nn as nn
from hydra.utils import instantiate

from profuse.models.base_model import BaseModel
from profuse.models.encoders.base import (
    BaseGOEncoder,
    BaseProteinEncoder,
    PrecomputedGOEncoder,
    PrecomputedProteinEncoder,
)
from profuse.models.fusion.base import BaseFusion
from profuse.models.fusion.latent_fusion import LatentFusion
from profuse.models.hub import HubBaseModel, register_model
from profuse.models.prediction_heads.classifier import (
    FunctionPredictionHead,
    normalize_function_head_config,
)
from profuse.models.schema.inputs import BatchGOInput, BatchProteinInput
from profuse.models.schema.outputs import (
    BatchAnnotationOutput,
    BatchProteinEmbeddingOutput,
    BatchResidueEmbeddingOutput,
)


def _load_json_if_path(value: Optional[Union[str, Dict[str, Any]]]) -> Optional[Union[str, Dict[str, Any]]]:
    if isinstance(value, str) and value.endswith(".json"):
        with open(value, "r") as f:
            return json.load(f)
    return value


def _num_terms_from_label2id(label2id: Optional[Union[str, Dict[str, int]]]) -> Optional[int]:
    loaded = _load_json_if_path(label2id)
    return len(loaded) if isinstance(loaded, dict) else None


def _target_config(module: nn.Module, target: str) -> Dict[str, Any]:
    cfg = module.get_config() if hasattr(module, "get_config") else {}
    return {"_target_": target, **dict(cfg)}


@register_model("protein_go_residual_fusion")
class ProteinGOResidualFusion(HubBaseModel):
    """Protein MLP logits plus a scaled GO-fusion correction.

    The model implements:

        final_logit_i = protein_mlp_i(protein)
                      + alpha * fusion_score_i(protein, GO_i)

    where ``fusion_score`` is typically cosine(project(protein), project(GO_i))
    plus a learned term bias from ``LatentFusion``.
    """

    def __init__(
        self,
        protein_encoder: Union[BaseProteinEncoder, Dict[str, Any], None] = None,
        protein_head: Union[FunctionPredictionHead, Dict[str, Any], None] = None,
        go_encoder: Union[BaseGOEncoder, Dict[str, Any], None] = None,
        fusion: Union[LatentFusion, Dict[str, Any], None] = None,
        featuriser: Optional[nn.Module] = None,
        go_featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        label2id: Optional[Union[str, Dict[str, int]]] = None,
        id2label: Optional[Union[str, Dict[int, str]]] = None,
        candidate_go_terms: Optional[List[str]] = None,
        fusion_scale_init: float = 1.0,
        learn_fusion_scale: bool = True,
    ):
        label2id = _load_json_if_path(label2id)
        id2label = _load_json_if_path(id2label)
        self.label2id = dict(label2id) if isinstance(label2id, Mapping) else None
        self.id2label = dict(id2label) if isinstance(id2label, Mapping) else None
        self.candidate_go_terms = candidate_go_terms

        if protein_encoder is None:
            protein_encoder = {"_target_": "profuse.models.encoders.base.PrecomputedProteinEncoder", "feature_key": "esm1b"}
        protein_encoder = instantiate(protein_encoder) if isinstance(protein_encoder, Mapping) else protein_encoder
        if not isinstance(protein_encoder, BaseProteinEncoder):
            raise TypeError(f"protein_encoder must be a BaseProteinEncoder, got {type(protein_encoder)}")

        num_terms = (
            len(candidate_go_terms)
            if candidate_go_terms is not None
            else _num_terms_from_label2id(self.label2id)
        )
        if num_terms is None:
            raise ValueError(
                "ProteinGOResidualFusion requires candidate_go_terms or label2id "
                "to determine the output dimension."
            )

        if isinstance(protein_head, FunctionPredictionHead):
            head = protein_head
            protein_head_cfg = protein_head.get_config()
        else:
            protein_head_cfg = normalize_function_head_config(
                protein_head,
                default_output_dim=num_terms,
                default_hidden_dims=[512],
                default_dropout=0.1,
            )
            protein_dim = getattr(protein_encoder, "output_dim", None) or protein_head_cfg.get("input_dim")
            if protein_dim in (None, 0, "auto"):
                protein_dim = 1280
            head = FunctionPredictionHead(
                input_dim=int(protein_dim),
                output_dim=int(protein_head_cfg["output_dim"]),
                hidden_dims=list(protein_head_cfg["hidden_dims"]),
                dropout=float(protein_head_cfg["dropout"]),
                activation=str(protein_head_cfg.get("activation", "relu")),
                residual=bool(protein_head_cfg.get("residual", False)),
            )

        if go_encoder is None:
            raise ValueError("ProteinGOResidualFusion requires a go_encoder.")
        go_encoder = instantiate(go_encoder) if isinstance(go_encoder, Mapping) else go_encoder
        if not isinstance(go_encoder, BaseGOEncoder):
            raise TypeError(f"go_encoder must be a BaseGOEncoder, got {type(go_encoder)}")

        if fusion is None:
            fusion = {}
        if isinstance(fusion, Mapping):
            fusion_cfg = dict(fusion)
            if fusion_cfg.get("learn_term_bias") and fusion_cfg.get("term_bias_num_terms") in (None, 0):
                fusion_cfg["term_bias_num_terms"] = num_terms
            target = fusion_cfg.get("_target_")
            if target and target != "profuse.models.fusion.latent_fusion.LatentFusion":
                fusion = instantiate(fusion_cfg)
            else:
                fusion_cfg.pop("_target_", None)
                fusion = LatentFusion(**fusion_cfg)
        if not isinstance(fusion, BaseFusion):
            raise TypeError(f"fusion must be a BaseFusion instance or config dict, got {type(fusion)}")

        featuriser = instantiate(featuriser) if isinstance(featuriser, Mapping) else featuriser
        go_featuriser = instantiate(go_featuriser) if isinstance(go_featuriser, Mapping) else go_featuriser
        task_transform = instantiate(task_transform) if isinstance(task_transform, Mapping) else task_transform

        super().__init__(
            protein_encoder=protein_encoder,
            pooling=None,
            heads=head,
            go_encoder=go_encoder,
            fusion={"crossmodal": fusion},
            featuriser=featuriser,
            go_featuriser=go_featuriser,
            task_transform=task_transform,
        )

        scale = torch.tensor(float(fusion_scale_init))
        if learn_fusion_scale:
            self.fusion_scale = nn.Parameter(scale)
        else:
            self.register_buffer("fusion_scale", scale)
        self.learn_fusion_scale = bool(learn_fusion_scale)

        self._init_kwargs = {
            "protein_encoder": _target_config(
                protein_encoder,
                "profuse.models.encoders.base.PrecomputedProteinEncoder"
                if isinstance(protein_encoder, PrecomputedProteinEncoder)
                else f"{protein_encoder.__class__.__module__}.{protein_encoder.__class__.__qualname__}",
            ),
            "protein_head": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                **dict(protein_head_cfg),
            },
            "go_encoder": _target_config(
                go_encoder,
                "profuse.models.encoders.base.PrecomputedGOEncoder"
                if isinstance(go_encoder, PrecomputedGOEncoder)
                else f"{go_encoder.__class__.__module__}.{go_encoder.__class__.__qualname__}",
            ),
            "fusion": fusion.get_config() if hasattr(fusion, "get_config") else {},
            "fusion_scale_init": float(fusion_scale_init),
            "learn_fusion_scale": bool(learn_fusion_scale),
            "label2id": self.label2id,
            "id2label": self.id2label,
            "candidate_go_terms": self.candidate_go_terms,
        }

    def bind_dataset(self, dataset_manager) -> None:
        super().bind_dataset(dataset_manager)
        if self.go_featuriser is not None and hasattr(self.go_featuriser, "term2id"):
            self.go_featuriser.term2id = dataset_manager.go_terms_to_ids
            self.go_featuriser.num_terms = len(dataset_manager.go_terms_to_ids)

    def _build_go_input(self, protein_input: BatchProteinInput, protein_repr: BatchProteinEmbeddingOutput) -> BatchGOInput:
        label2id = self.label2id
        if label2id is None and self.go_featuriser is not None:
            term2id = getattr(self.go_featuriser, "term2id", None)
            if isinstance(term2id, dict) and term2id:
                label2id = term2id
                self.label2id = term2id
                if self.id2label is None:
                    self.id2label = {v: k for k, v in term2id.items()}
        if label2id is None:
            raise ValueError("ProteinGOResidualFusion requires label2id or go_input.")

        terms = self.candidate_go_terms or list(label2id.keys())
        batch_size = int(protein_repr.embeddings.shape[0])
        return BatchGOInput(go_terms=[terms] * batch_size)

    def forward(
        self,
        protein_input: BatchProteinInput,
        go_input: Optional[BatchGOInput] = None,
    ) -> BatchAnnotationOutput:
        if self.featuriser is not None:
            protein_input = self.featuriser(protein_input)
        if self.task_transform is not None:
            protein_input = self.task_transform(protein_input)

        protein_repr = self.protein_encoder(protein_input)
        if isinstance(protein_repr, BatchResidueEmbeddingOutput):
            raise ValueError("ProteinGOResidualFusion expects protein-level embeddings.")
        if not isinstance(protein_repr, BatchProteinEmbeddingOutput):
            raise TypeError(f"protein_encoder returned {type(protein_repr)}")

        protein_logits = self.heads[0](protein_repr).logits

        if go_input is None:
            go_input = self._build_go_input(protein_input, protein_repr)
        if self.go_featuriser is not None:
            go_input = self.go_featuriser(go_input)
        go_repr = self.go_encoder(go_input)
        fusion_scores = self.fusions["crossmodal"](protein_repr, go_repr).embeddings

        if fusion_scores.shape != protein_logits.shape:
            raise ValueError(
                "Residual fusion score shape must match protein logits shape, "
                f"got {fusion_scores.shape} vs {protein_logits.shape}."
            )

        return BatchAnnotationOutput(
            logits=protein_logits + self.fusion_scale * fusion_scores,
            protein_ids=protein_input.protein_ids,
        )

    def to_config_dict(self) -> Dict[str, Any]:
        return {
            "model_key": getattr(self, "model_key", "protein_go_residual_fusion"),
            "schema_version": 1,
            "kind": "di",
            "di": self._init_kwargs,
        }

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "ProteinGOResidualFusion":
        if cfg.get("kind") != "di":
            raise ValueError(f"Unsupported config kind: {cfg.get('kind')}")
        return cls(**cfg["di"])
