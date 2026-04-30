from __future__ import annotations

from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict, is_dataclass
import json
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchAnnotationOutput
from profuse.models.encoders.base import BaseProteinEncoder, BaseGOEncoder, PrecomputedProteinEncoder
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.fusion.latent_fusion import LatentFusion
from profuse.models.encoders.sequence.esm import ESMProteinEncoder, ESMEncoderConfig
from profuse.models.encoders.go.sbert import SBertGOEncoder
from profuse.models.pooling.base import ReducePooling, ReducePoolingConfig

CLASSWISE_REFINEMENT_HIDDEN_DIMS = [512]
CLASSWISE_REFINEMENT_DROPOUT = 0.1
CLASSWISE_REFINEMENT_ACTIVATION = "relu"
CLASSWISE_REFINEMENT_RESIDUAL = False


def _load_json_if_path(value: Optional[Union[str, Dict[str, Any]]]) -> Optional[Union[str, Dict[str, Any]]]:
    if isinstance(value, str) and value.endswith(".json"):
        with open(value, "r") as f:
            return json.load(f)
    return value


def _plain_config(value: Any) -> Any:
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _instantiate_if_target(value: Any) -> Any:
    if isinstance(value, dict) and value.get("_target_"):
        return instantiate(value)
    return value


def _default_classwise_refinement_head_config() -> Dict[str, Any]:
    return {
        "hidden_dims": list(CLASSWISE_REFINEMENT_HIDDEN_DIMS),
        "dropout": CLASSWISE_REFINEMENT_DROPOUT,
        "activation": CLASSWISE_REFINEMENT_ACTIVATION,
        "residual": CLASSWISE_REFINEMENT_RESIDUAL,
    }


def _infer_label_dim(go_encoder: BaseGOEncoder) -> Optional[int]:
    if hasattr(go_encoder, "output_dim"):
        try:
            return int(getattr(go_encoder, "output_dim"))
        except Exception:
            pass
    model = getattr(go_encoder, "model", None)
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "d_model", "dim"):
        if cfg is not None and hasattr(cfg, attr):
            val = getattr(cfg, attr)
            if val is not None:
                return int(val)
    return None


def _infer_num_terms(
    *,
    candidate_go_terms: Optional[List[str]],
    label2id: Optional[Dict[str, int]],
    head_cfg: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    if candidate_go_terms is not None:
        return len(candidate_go_terms)
    if label2id is not None:
        loaded = _load_json_if_path(label2id)
        if isinstance(loaded, dict):
            return len(loaded)
    if head_cfg is not None:
        output_dim = head_cfg.get("output_dim")
        if output_dim not in (None, 0, "auto"):
            return int(output_dim)
    return None


@dataclass
class ProteinGOFusionConfig:
    protein_encoder: ESMEncoderConfig = field(default_factory=lambda: ESMEncoderConfig(
        path="~/.cache/profuse/esm",
        model="ESM-2-8M",
        finetune=False,
        layers=None,
    ))
    pooling: ReducePoolingConfig = field(default_factory=lambda: ReducePoolingConfig("mean"))
    go_encoder: Dict[str, Any] = field(default_factory=dict)
    fusion: Dict[str, Any] = field(default_factory=dict)
    head: Dict[str, Any] = field(default_factory=_default_classwise_refinement_head_config)
    featuriser: Optional[Any] = None
    go_featuriser: Optional[Any] = None
    task_transform: Optional[Any] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None
    candidate_go_terms: Optional[List[str]] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "protein_encoder": self.protein_encoder,
            "pooling": self.pooling,
            "go_encoder": self.go_encoder,
            "fusion": self.fusion,
            "head": self.head,
            "featuriser": self.featuriser,
            "go_featuriser": self.go_featuriser,
            "task_transform": self.task_transform,
            "label2id": self.label2id,
            "id2label": self.id2label,
            "candidate_go_terms": self.candidate_go_terms,
        }


@register_model("protein_go_fusion")
class ProteinGOFusion(HubBaseModel):
    """
    Protein and GO embedding fusion model.

    Combines a protein encoder, a GO encoder, crossmodal latent fusion, and a
    classwise prediction head.
    """

    def __init__(
        self,
        protein_encoder: Union[BaseProteinEncoder, ESMEncoderConfig, Dict[str, Any], None] = None,
        pooling: Union[ReducePoolingConfig, Dict[str, Any], None] = None,
        go_encoder: Union[BaseGOEncoder, Dict[str, Any], None] = None,
        fusion: Union[LatentFusion, Dict[str, Any], None] = None,
        head: Union[FunctionPredictionHead, Dict[str, Any], None] = None,
        featuriser: Optional[nn.Module] = None,
        go_featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
        candidate_go_terms: Optional[List[str]] = None,
    ):
        protein_encoder = _plain_config(protein_encoder)
        pooling = _plain_config(pooling)
        go_encoder = _plain_config(go_encoder)
        fusion = _plain_config(fusion)
        head = _plain_config(head)
        featuriser = _plain_config(featuriser)
        go_featuriser = _plain_config(go_featuriser)
        task_transform = _plain_config(task_transform)
        label2id = _plain_config(label2id)
        id2label = _plain_config(id2label)
        candidate_go_terms = _plain_config(candidate_go_terms)

        # --------------------------
        # Normalize protein encoder
        # --------------------------
        protein_encoder_cfg: Dict[str, Any] = {}
        if protein_encoder is None:
            protein_encoder = ESMEncoderConfig(model="ESM-2-8M", finetune=False, layers=None)
        if is_dataclass(protein_encoder):
            protein_encoder_cfg = asdict(protein_encoder)
            protein_encoder = protein_encoder_cfg

        if isinstance(protein_encoder, dict):
            protein_encoder_cfg = dict(protein_encoder)
            target = protein_encoder_cfg.get("_target_")
            if target:
                protein_encoder = instantiate(protein_encoder_cfg)
            else:
                protein_encoder = ESMProteinEncoder(**protein_encoder)
        elif isinstance(protein_encoder, nn.Module):
            protein_encoder_cfg = (
                protein_encoder.get_config() if hasattr(protein_encoder, "get_config") else {}
            )
        else:
            raise TypeError(
                f"protein_encoder must be a module, config dict, or ESMEncoderConfig. Got {type(protein_encoder)}"
            )

        # --------------------------
        # Normalize pooling
        # --------------------------
        pooling_cfg: Optional[Dict[str, Any]] = None
        if is_dataclass(pooling):
            pooling_cfg = asdict(pooling)
            pooling = pooling_cfg

        if pooling is None:
            if isinstance(protein_encoder, PrecomputedProteinEncoder):
                pooling_cfg = None
            else:
                pooling_cfg = {"reduce_fn": "mean"}
                pooling = ReducePooling(**pooling_cfg)
        elif isinstance(pooling, dict):
            pooling_cfg = dict(pooling)
            target = pooling_cfg.get("_target_")
            if target:
                pooling = instantiate(pooling_cfg)
            else:
                pooling = ReducePooling(**pooling)
        elif isinstance(pooling, nn.Module):
            reduce_fn = getattr(pooling, "reduce_fn", None)
            pooling_cfg = {"reduce_fn": reduce_fn} if reduce_fn is not None else None
        else:
            raise TypeError(f"pooling must be a module, config dict, or ReducePoolingConfig. Got {type(pooling)}")

        # --------------------------
        # Normalize GO encoder
        # --------------------------
        go_encoder_cfg: Dict[str, Any] = {}
        if go_encoder is None:
            go_encoder = SBertGOEncoder()
            go_encoder_cfg = (
                go_encoder.get_config() if hasattr(go_encoder, "get_config") else {}
            )
        elif isinstance(go_encoder, dict):
            go_encoder_cfg = dict(go_encoder)
            target = go_encoder_cfg.get("_target_")
            if target:
                go_encoder = instantiate(go_encoder_cfg)
            else:
                go_encoder = SBertGOEncoder(**go_encoder)
        elif isinstance(go_encoder, nn.Module):
            go_encoder_cfg = go_encoder.get_config() if hasattr(go_encoder, "get_config") else {}
        else:
            raise TypeError(
                f"go_encoder must be a module or config dict. Got {type(go_encoder)}"
            )

        # --------------------------
        # Normalize fusion (LatentFusion)
        # --------------------------
        fusion_cfg: Dict[str, Any]
        if fusion is None:
            fusion_cfg = {}
        elif is_dataclass(fusion):
            fusion_cfg = asdict(fusion)
            fusion = fusion_cfg
        elif isinstance(fusion, dict):
            fusion_cfg = dict(fusion)
        elif isinstance(fusion, nn.Module):
            fusion_cfg = {}
        else:
            raise TypeError(f"fusion must be a module or config dict. Got {type(fusion)}")

        if isinstance(fusion, dict) and "crossmodal" in fusion_cfg:
            crossmodal_fusion = fusion_cfg["crossmodal"]
            if isinstance(crossmodal_fusion, dict):
                if crossmodal_fusion.get("protein_dim") in (None, 0):
                    crossmodal_fusion["protein_dim"] = getattr(protein_encoder, "output_dim", None)
                if crossmodal_fusion.get("label_dim") in (None, 0):
                    crossmodal_fusion["label_dim"] = _infer_label_dim(go_encoder)
                if (
                    crossmodal_fusion.get("learn_term_bias")
                    and crossmodal_fusion.get("term_bias_num_terms") in (None, 0)
                ):
                    num_terms = _infer_num_terms(
                        candidate_go_terms=candidate_go_terms,
                        label2id=label2id,
                    )
                    if num_terms is not None:
                        crossmodal_fusion["term_bias_num_terms"] = num_terms
                target = crossmodal_fusion.get("_target_")
                if target and target != "profuse.models.fusion.latent_fusion.LatentFusion":
                    fusion = instantiate(crossmodal_fusion)
                else:
                    crossmodal_fusion.pop("_target_", None)
                    fusion = LatentFusion(**crossmodal_fusion)
            elif isinstance(crossmodal_fusion, nn.Module):
                fusion = crossmodal_fusion
            else:
                raise TypeError(
                    "fusion['crossmodal'] must be a module or LatentFusion config dict. "
                    f"Got {type(crossmodal_fusion)}"
                )
            fusion_cfg = (
                fusion.get_config() if hasattr(fusion, "get_config") else {"crossmodal": {}}
            )
        elif isinstance(fusion, dict) or fusion is None:
            # Infer dims if not provided
            if fusion_cfg.get("protein_dim") in (None, 0):
                fusion_cfg["protein_dim"] = getattr(protein_encoder, "output_dim", None)
            if fusion_cfg.get("label_dim") in (None, 0):
                fusion_cfg["label_dim"] = _infer_label_dim(go_encoder)
            if (
                fusion_cfg.get("learn_term_bias")
                and fusion_cfg.get("term_bias_num_terms") in (None, 0)
            ):
                num_terms = _infer_num_terms(
                    candidate_go_terms=candidate_go_terms,
                    label2id=label2id,
                )
                if num_terms is not None:
                    fusion_cfg["term_bias_num_terms"] = num_terms
            target = fusion_cfg.get("_target_")
            if target and target != "profuse.models.fusion.latent_fusion.LatentFusion":
                fusion = instantiate(fusion_cfg)
            else:
                fusion_cfg.pop("_target_", None)
                fusion = LatentFusion(**fusion_cfg)

        # --------------------------
        # Normalize head (FunctionPredictionHead)
        # --------------------------
        head_cfg: Dict[str, Any]
        if head is None:
            head_cfg = _default_classwise_refinement_head_config()
        elif is_dataclass(head):
            head_cfg = asdict(head)
            head = head_cfg
        elif isinstance(head, dict):
            head_cfg = dict(head)
            target = head_cfg.get("_target_")
            if target and target != "profuse.models.prediction_heads.classifier.FunctionPredictionHead":
                head = instantiate(head_cfg)
        elif isinstance(head, nn.Module):
            head_cfg = head.get_config() if hasattr(head, "get_config") else {}
        else:
            raise TypeError(f"head must be a module or config dict. Got {type(head)}")

        if isinstance(head, dict) or head is None:
            # input_dim tracks the representation emitted by the configured fusion.
            # Classwise fusions emit C scores, while representation fusions can emit
            # a latent vector such as GOAwareProteinAttentionFusion.latent_dim.
            num_classes = head_cfg.get("output_dim", 0)
            if num_classes in (None, "", "auto"):
                num_classes = 0
            num_classes = int(num_classes)
            if num_classes <= 0 and candidate_go_terms is not None:
                num_classes = len(candidate_go_terms)
            if num_classes <= 0 and label2id is not None:
                loaded = _load_json_if_path(label2id)
                if isinstance(loaded, dict):
                    num_classes = len(loaded)

            if num_classes <= 0:
                raise ValueError(
                    "FunctionPredictionHead requires output_dim > 0. "
                    "Provide it in head config, or supply candidate_go_terms / label2id."
                )
            if head_cfg.get("input_dim") in (None, 0, "", "auto"):
                fusion_output_dim = getattr(fusion, "output_dim", None)
                head_cfg["input_dim"] = (
                    int(fusion_output_dim)
                    if fusion_output_dim not in (None, 0)
                    else num_classes
                )
            if head_cfg.get("output_dim") in (None, 0, "", "auto"):
                head_cfg["output_dim"] = num_classes
            head_cfg.setdefault("hidden_dims", list(CLASSWISE_REFINEMENT_HIDDEN_DIMS))
            head_cfg.setdefault("dropout", CLASSWISE_REFINEMENT_DROPOUT)
            head_cfg.setdefault("activation", CLASSWISE_REFINEMENT_ACTIVATION)
            head_cfg.setdefault("residual", CLASSWISE_REFINEMENT_RESIDUAL)
            head_cfg.pop("_target_", None)
            head = FunctionPredictionHead(**head_cfg)
            
        featuriser = _instantiate_if_target(featuriser)
        go_featuriser = _instantiate_if_target(go_featuriser)
        task_transform = _instantiate_if_target(task_transform)

        super().__init__(
            protein_encoder=protein_encoder,
            go_encoder=go_encoder,
            pooling=pooling,
            fusion={"crossmodal": fusion},
            heads=head,
            featuriser=featuriser,
            go_featuriser=go_featuriser,
            task_transform=task_transform,
        )

        # label maps
        self.label2id = _load_json_if_path(label2id)
        self.id2label = _load_json_if_path(id2label) if id2label is not None else None
        self.candidate_go_terms = candidate_go_terms

        # caches for serialization
        self._config_cache: Optional[ProteinGOFusionConfig] = None
        self._init_kwargs: Dict[str, Any] = {
            "protein_encoder": protein_encoder_cfg,
            "pooling": pooling_cfg,
            "go_encoder": go_encoder_cfg,
            "fusion": fusion_cfg,
            "head": head_cfg,
            "featuriser": (
                asdict(featuriser.cfg)
                if featuriser is not None
                and hasattr(featuriser, "cfg")
                and is_dataclass(featuriser.cfg)
                else getattr(featuriser, "cfg", None)
            ),
            "go_featuriser": (
                asdict(go_featuriser.cfg)
                if go_featuriser is not None
                and hasattr(go_featuriser, "cfg")
                and is_dataclass(go_featuriser.cfg)
                else getattr(go_featuriser, "cfg", None)
            ),
            "task_transform": (
                task_transform.__class__.__name__ if task_transform is not None else None
            ),
            "label2id": self.label2id,
            "id2label": self.id2label,
            "candidate_go_terms": candidate_go_terms,
        }

        # print trainable modules for debugging 
        trainable_modules = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable_modules.append(name)
        print(f"Trainable modules in ProteinGOFusion: {trainable_modules}")

    def bind_dataset(self, dataset_manager) -> None:
        """Inject label maps and go_featuriser vocab from dataset manager."""
        super().bind_dataset(dataset_manager)
        if self.go_featuriser is not None and hasattr(self.go_featuriser, "term2id"):
            self.go_featuriser.term2id = dataset_manager.go_terms_to_ids
            self.go_featuriser.num_terms = len(dataset_manager.go_terms_to_ids)

    def forward(
        self,
        protein_input: BatchProteinInput,
        go_input: Optional[BatchGOInput] = None,
    ) -> BatchAnnotationOutput:
        if go_input is None:
            # Auto-construct go_input from the model's label vocabulary.
            # All candidate GO terms are used as a single shared set across the batch.
            label2id = self.label2id
            if label2id is None and self.go_featuriser is not None:
                term2id = getattr(self.go_featuriser, "term2id", None)
                if isinstance(term2id, dict) and term2id:
                    label2id = term2id
                    self.label2id = term2id
                    if self.id2label is None:
                        self.id2label = {v: k for k, v in term2id.items()}

            if label2id is None:
                raise ValueError(
                    "ProteinGOFusion requires go_input or label2id to provide GO term embeddings."
                )
            all_terms = list(label2id.keys())
            if protein_input.protein_ids is not None:
                B = len(protein_input.protein_ids)
            elif protein_input.sequences is not None:
                B = len(protein_input.sequences)
            else:
                raise ValueError(
                    "Cannot infer batch size to auto-construct GO input for ProteinGOFusion."
                )
            go_input = BatchGOInput(go_terms=[all_terms] * B)
        return super().forward(protein_input, go_input)

    # --------------------------
    # Builders
    # --------------------------
    @classmethod
    def from_config(cls, cfg: ProteinGOFusionConfig) -> "ProteinGOFusion":
        if cfg.label2id is not None and isinstance(cfg.label2id, str):
            with open(cfg.label2id, "r") as f:
                cfg.label2id = json.load(f)
        if cfg.id2label is not None and isinstance(cfg.id2label, str):
            with open(cfg.id2label, "r") as f:
                cfg.id2label = json.load(f)

        model = cls(
            protein_encoder=cfg.protein_encoder,
            pooling=cfg.pooling,
            go_encoder=cfg.go_encoder,
            fusion=cfg.fusion,
            head=cfg.head,
            featuriser=cfg.featuriser,
            go_featuriser=cfg.go_featuriser,
            task_transform=cfg.task_transform,
            label2id=cfg.label2id,
            id2label=cfg.id2label,
            candidate_go_terms=cfg.candidate_go_terms,
        )
        model._config_cache = cfg
        return model

    # --------------------------
    # Serialization
    # --------------------------
    def to_config_dict(self) -> Dict[str, Any]:
        base = {
            "model_key": getattr(self, "model_key", "protein_go_fusion"),
            "schema_version": 1,
        }

        if self._config_cache is not None:
            c = self._config_cache
            base.update(
                {
                    "kind": "generic",
                    "protein_go_fusion_config": {
                        "protein_encoder": asdict(c.protein_encoder)
                        if is_dataclass(c.protein_encoder)
                        else c.protein_encoder,
                        "pooling": asdict(c.pooling) if is_dataclass(c.pooling) else c.pooling,
                        "go_encoder": c.go_encoder,
                        "fusion": c.fusion,
                        "head": c.head,
                        "featuriser": c.featuriser,
                        "go_featuriser": c.go_featuriser,
                        "task_transform": c.task_transform,
                        "label2id": c.label2id,
                        "id2label": c.id2label,
                        "candidate_go_terms": c.candidate_go_terms,
                    },
                }
            )
            return base

        # Fallback DI snapshot
        base.update(
            {
                "kind": "di",
                "di": {
                    "protein_encoder": self._init_kwargs.get("protein_encoder", {}),
                    "pooling": self._init_kwargs.get("pooling", {}),
                    "go_encoder": self._init_kwargs.get("go_encoder", {}),
                    "fusion": self._init_kwargs.get("fusion", {}),
                    "head": self._init_kwargs.get("head", {}),
                    "featuriser": self._init_kwargs.get("featuriser"),
                    "go_featuriser": self._init_kwargs.get("go_featuriser"),
                    "task_transform": self._init_kwargs.get("task_transform"),
                    "label2id": self._init_kwargs.get("label2id"),
                    "id2label": self._init_kwargs.get("id2label"),
                    "candidate_go_terms": self._init_kwargs.get("candidate_go_terms"),
                },
            }
        )
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "ProteinGOFusion":
        kind = cfg.get("kind")
        if kind == "generic":
            pc = cfg["protein_go_fusion_config"]
            return cls.from_config(
                ProteinGOFusionConfig(
                    protein_encoder=ESMEncoderConfig(**pc["protein_encoder"])
                    if pc.get("protein_encoder")
                    else ESMEncoderConfig(),
                    pooling=ReducePoolingConfig(**pc["pooling"])
                    if pc.get("pooling")
                    else ReducePoolingConfig("mean"),
                    go_encoder=pc.get("go_encoder", {}),
                    fusion=pc.get("fusion", {}),
                    head=pc.get("head", {}),
                    featuriser=pc.get("featuriser"),
                    go_featuriser=pc.get("go_featuriser"),
                    task_transform=None,
                    label2id=pc.get("label2id"),
                    id2label=pc.get("id2label"),
                    candidate_go_terms=pc.get("candidate_go_terms"),
                )
            )

        if kind == "di":
            pc = cfg["di"]
            return cls(
                protein_encoder=pc.get("protein_encoder", {}),
                pooling=pc.get("pooling", {}),
                go_encoder=pc.get("go_encoder", {}),
                fusion=pc.get("fusion", {}),
                head=pc.get("head", {}),
                featuriser=pc.get("featuriser"),
                go_featuriser=pc.get("go_featuriser"),
                task_transform=None,
                label2id=pc.get("label2id"),
                id2label=pc.get("id2label"),
                candidate_go_terms=pc.get("candidate_go_terms"),
            )

        raise ValueError(f"Unsupported config kind: {kind}")

if __name__ == "__main__":
    # Example usage
    model = ProteinGOFusion(
        protein_encoder=ESMEncoderConfig(model="ESM-2-8M", finetune=False, layers=None),
        go_encoder=SBertGOEncoder(obo_path="data/benchmarks/cafa5/go-basic.obo"),
        fusion={"crossmodal": {"protein_dim": 320, "label_dim": 768}},
        head={"hidden_dims": [512], "dropout": 0.1, "activation": "relu"},
        label2id={"GO:0008150": 0, "GO:0003674": 1, "GO:0005575": 2},
    )
    print(model)
    input = BatchProteinInput(sequences=["MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDWQNYTPG", "MKQLTWLLFTIGFCWAQYH"])
    go_input = BatchGOInput(go_terms=[["GO:0008150", "GO:0003674", "GO:0005575"]])
    output = model(input, go_input)
    print(output)
