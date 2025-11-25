import abc
import logging
from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Union, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from profuse.models.base_model import BaseModel
from profuse.models.baselines.base import Baseline
from profuse.data.dataset import ProteinRecord
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchAnnotationOutput

logger = logging.getLogger(__name__)

@dataclass
class EnsembleMemberConfig:
    """
    Serializable configuration for a single ensemble member.

    kind:
      - "neural": a profuse BaseModel that uses ProfuseHubMixin
      - "baseline": a Baseline that uses ProfuseHubArtifactMixin
    source:
      - HF repo id or local directory path (passed to .from_pretrained())
    """
    name: str
    kind: str                # "neural" or "baseline"
    source: str
    weight: float = 1.0
    use_probabilities: bool = True  # for neural members
    baseline_cls: Optional[str] = None  # fully qualified class path for baselines
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "weight": self.weight,
            "use_probabilities": self.use_probabilities,
            "baseline_cls": self.baseline_cls,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnsembleMemberConfig":
        return cls(
            name=d["name"],
            kind=d["kind"],
            source=d["source"],
            weight=d.get("weight", 1.0),
            use_probabilities=d.get("use_probabilities", True),
            baseline_cls=d.get("baseline_cls"),
            extra=d.get("extra", {}) or {},
        )


class EnsembleMember(abc.ABC):
    """
    Abstract adapter for any model that can produce per-label scores
    in a shared label space.
    """

    def __init__(self, name: str, weight: float = 1.0, source: Optional[str] = None):
        self.name = name
        self.weight = float(weight)
        self.source = source  # HF repo/local path (for serialization)

    @abc.abstractmethod
    def predict_scores(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
        label_map: Dict[str, int],
    ) -> torch.Tensor:
        """
        Return tensor of shape [B, L] with scores aligned to label_map.
        """
        raise NotImplementedError


# ----------------------------------------------------------------------
# Neural member wrapper 
# ----------------------------------------------------------------------

class NeuralEnsembleMember(EnsembleMember):
    """
    Wraps a profuse BaseModel that is itself HF-publishable via ProfuseHubMixin.

    If `model` is None but `source` is set, the underlying model will be lazily
    loaded from HF/local on first use, using the MODEL_REGISTRY and
    ProfuseHubMixin.from_pretrained().
    """

    def __init__(
        self,
        name: str,
        model: Optional[BaseModel] = None,
        *,
        source: Optional[str] = None,
        weight: float = 1.0,
        use_probabilities: bool = True,
    ):
        super().__init__(name=name, weight=weight, source=source)
        if model is None and source is None:
            raise ValueError(
                f"NeuralEnsembleMember('{name}') requires either a model instance "
                f"or a HF/local 'source'."
            )
        self._model: Optional[BaseModel] = model
        self.use_probabilities = use_probabilities

    @property
    def model(self) -> BaseModel:
        # Lazy load from HF/local if needed
        if self._model is None:
            if not self.source:
                raise RuntimeError(
                    f"NeuralEnsembleMember '{self.name}' has no model and no source."
                )
            logger.info(f"[Ensemble] Lazy-loading neural member '{self.name}' from {self.source}")
            # We don't know the class in advance, but the member repo config.json
            # contains model_key; we can let ProfuseHubMixin + MODEL_REGISTRY
            # resolve it for us via model_cls.from_pretrained(source).
            # We just need to read config.json once to discover model_key.
            config_path = (
                os.path.join(self.source, "config.json")
                if os.path.isdir(self.source)
                else None
            )
            if config_path is None:
                # HF repo: download config.json to temp via huggingface_hub
                from huggingface_hub import hf_hub_download

                config_path = hf_hub_download(
                    repo_id=self.source,
                    filename="config.json",
                    local_files_only=False,
                )
            import json

            with open(config_path) as f:
                cfg = json.load(f)
            model_key = cfg.get("model_key")
            if not model_key:
                raise ValueError(
                    f"Could not find 'model_key' in config.json for member '{self.name}'."
                )
            model_cls = MODEL_REGISTRY.get(model_key)
            if model_cls is None:
                raise ValueError(
                    f"Unknown model_key '{model_key}' for member '{self.name}'. "
                    f"Import and register the model class before loading the ensemble."
                )
            self._model = model_cls.from_pretrained(self.source)  # type: ignore[arg-type]
        return self._model

    def predict_scores(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
        label_map: Dict[str, int],
    ) -> torch.Tensor:
        m = self.model
        m.eval()
        with torch.no_grad():
            out: BatchAnnotationOutput = m.predict(protein_input, go_input)
            logits = out.logits  # [B, num_labels_member]

            if logits.shape[1] != len(label_map):
                raise ValueError(
                    f"Neural member '{self.name}' output dim={logits.shape[1]} "
                    f"!= len(label_map)={len(label_map)}. "
                    "For now, we assume the same label ordering; add an explicit "
                    "GO-term mapping if needed."
                )

            if self.use_probabilities:
                scores = torch.sigmoid(logits)
            else:
                scores = logits
        return scores


# ----------------------------------------------------------------------
# Baseline member wrapper (for Baseline / AlignmentBasedBaseline)
# ----------------------------------------------------------------------
class BaselineEnsembleMember(EnsembleMember):
    """
    Wraps a Baseline / AlignmentBasedBaseline that uses ProfuseHubArtifactMixin.

    HF serialization:
      - baseline_cls: fully-qualified class path (module.ClassName), e.g.
        "profuse.models.baselines.blast.BLASTBaseline",
        "profuse.models.baselines.mmseqs.MMseqsBaseline",
        "profuse.models.baselines.diamond.DIAMONDBaseline"
      - source: HF repo id or local dir

    Note:
      The ensemble config does NOT store the dataset-specific id_to_record mapping;
      after loading the ensemble, you are expected to set:

          member.id_to_record = your_dataset.records

      before calling predict().
    """

    def __init__(
        self,
        name: str,
        baseline: Optional[Baseline] = None,
        *,
        source: Optional[str] = None,
        weight: float = 1.0,
        baseline_cls: Optional[str] = None,
        id_to_record: Optional[Dict[str, ProteinRecord]] = None,
    ):
        super().__init__(name=name, weight=weight, source=source)

        # Decide baseline_cls_path:
        if baseline is not None:
            # Infer fully-qualified class path from the actual instance
            inferred_cls = f"{baseline.__class__.__module__}.{baseline.__class__.__name__}"
            if baseline_cls is not None and baseline_cls != inferred_cls:
                logger.warning(
                    f"[Ensemble] baseline_cls='{baseline_cls}' does not match "
                    f"inferred '{inferred_cls}' for member '{name}'. "
                    f"Using inferred class path."
                )
            self.baseline_cls_path = inferred_cls
        else:
            # No instance; rely on baseline_cls from config
            self.baseline_cls_path = baseline_cls

        if baseline is None and (source is None or self.baseline_cls_path is None):
            raise ValueError(
                f"BaselineEnsembleMember('{name}') requires either a baseline instance "
                f"OR (source + inferable baseline class)."
            )

        self._baseline: Optional[Baseline] = baseline
        self.id_to_record: Dict[str, ProteinRecord] = id_to_record or {}

    @property
    def baseline(self) -> Baseline:
        if self._baseline is None:
            if not self.source or not self.baseline_cls_path:
                raise RuntimeError(
                    f"BaselineEnsembleMember '{self.name}' cannot load baseline: "
                    f"missing source or baseline_cls_path."
                )
            logger.info(f"[Ensemble] Lazy-loading baseline member '{self.name}' from {self.source}")

            module_name, cls_name = self.baseline_cls_path.rsplit(".", 1)
            module = importlib.import_module(module_name)
            cls = getattr(module, cls_name)
            # Baseline subclasses are HF-artifact aware via ProfuseHubArtifactMixin
            self._baseline = cls.from_pretrained(self.source)  # type: ignore[arg-type]
        return self._baseline

    def _scores_for_single(
        self,
        protein_id: str,
        *,
        label_map: Dict[str, int],
    ) -> torch.Tensor:
        num_labels = len(label_map)
        scores = torch.zeros(num_labels, dtype=torch.float32)

        record = self.id_to_record.get(protein_id)
        if record is None:
            return scores

        if hasattr(self.baseline, "predict_with_scores"):
            try:
                preds = self.baseline.predict_with_scores(protein_id, record)  # type: ignore[arg-type]
            except TypeError:
                preds = self.baseline.predict_with_scores(protein_id)  # type: ignore[call-arg]
        else:
            try:
                terms: Sequence[str] = self.baseline.predict(protein_id, record)  # type: ignore[arg-type]
            except TypeError:
                terms = self.baseline.predict(protein_id)  # type: ignore[call-arg]
            preds = [(go, 1.0 / (i + 1)) for i, go in enumerate(terms)]

        for term, s in preds:
            idx = label_map.get(term)
            if idx is not None:
                scores[idx] = float(s)

        return scores

    def predict_scores(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
        label_map: Dict[str, int],
    ) -> torch.Tensor:
        batch_ids = list(protein_input.protein_ids)
        rows = []
        for pid in batch_ids:
            scores = self._scores_for_single(pid, label_map=label_map)
            rows.append(scores.unsqueeze(0))
        if not rows:
            return torch.zeros(0, len(label_map), dtype=torch.float32)
        return torch.cat(rows, dim=0)  # [B, L]



# profuse/models/ensemble.py (continue)

class EnsembleCombiner(abc.ABC, nn.Module):
    """
    Combines member score tensors into a final score tensor.

    Each member produces [B, L]; we also get member weights as a list.
    """

    @abc.abstractmethod
    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        """
        Args:
            member_scores: list of [B, L] tensors, one per member
            member_weights: list of float weights (same length)

        Returns:
            [B, L] tensor of combined scores.
        """
        raise NotImplementedError


class WeightedSumCombiner(EnsembleCombiner):
    """
    Simple weighted sum (optionally normalized).
    """

    def __init__(self, normalize_weights: bool = True):
        super().__init__()
        self.normalize_weights = normalize_weights

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        if not member_scores:
            raise ValueError("WeightedSumCombiner: no member_scores provided.")

        device = member_scores[0].device
        weights = torch.tensor(member_weights, dtype=torch.float32, device=device)

        if self.normalize_weights:
            w_sum = weights.sum()
            if w_sum > 0:
                weights = weights / w_sum

        # stack: [M, B, L]
        stacked = torch.stack(member_scores, dim=0)  # [M, B, L]
        weights = weights.view(-1, 1, 1)            # [M, 1, 1]
        combined = (stacked * weights).sum(dim=0)   # [B, L]
        return combined


# profuse/models/ensemble.py (continue)

class MetaLearnerCombiner(EnsembleCombiner):
    """
    Uses an external ML model (e.g., sklearn RandomForestClassifier)
    on top of concatenated member scores.
    """

    def __init__(self, meta_estimator: Any):
        """
        meta_estimator: must implement fit(X, y) and predict_proba(X)
        where X is [n_samples, M*L].
        """
        super().__init__()
        self.meta_estimator = meta_estimator

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        if not member_scores:
            raise ValueError("MetaLearnerCombiner: no member_scores provided.")

        # Concatenate along feature dimension: [B, M*L]
        # Here we ignore member_weights; if desired, you can multiply member_scores
        # by weights before concatenation.
        batch = member_scores[0].shape[0]
        concatenated = torch.cat(member_scores, dim=1)  # [B, M*L]

        # sklearn works on CPU / numpy
        X = concatenated.detach().cpu().numpy()
        proba = self.meta_estimator.predict_proba(X)  # [B, K] or [B, 2] for binary

        # For multi-label GO, you'd typically use one meta-estimator per label,
        # or a multi-output estimator. Here we assume the meta-estimator returns
        # probabilities per label (same L).
        proba_tensor = torch.from_numpy(proba).to(concatenated.device).float()
        return proba_tensor

    def fit(
        self,
        member_scores: List[torch.Tensor],
        y_true: torch.Tensor,
    ) -> None:
        """
        Train the meta-learner. `y_true` should be compatible with meta_estimator
        (e.g., class indices for single-label; multi-hot for multi-label with
        a multi-output estimator).
        """
        concatenated = torch.cat(member_scores, dim=1)  # [N, M*L]
        X = concatenated.detach().cpu().numpy()
        y = y_true.detach().cpu().numpy()
        self.meta_estimator.fit(X, y)
        raise NotImplementedError("MetaLearnerCombiner.fit() is not implemented.")
        return proba
    
@register_model("ensemble")
class EnsembleModel(nn.Module, ProfuseHubMixin):
    """
    HF-aware ensemble.

    - Saved via ProfuseHubMixin._save_pretrained():
        * config.json: model_key="ensemble", members, combiner settings, etc.
        * label_map.json: GO term -> index mapping (if self.label_map is set)
        * pytorch_model.safetensors: empty or tiny (no real parameters)
    - Loaded via ProfuseHubMixin.from_pretrained(), which:
        * Reads config.json and label_map.json
        * Calls EnsembleModel.from_config_dict(cfg)
        * Attaches label_map
        * Loads (empty) weights
    """

    def __init__(
        self,
        members: List[EnsembleMember],
        label_map: Dict[str, int],
        combiner: Optional[EnsembleCombiner] = None,
        apply_sigmoid: bool = False,
    ):
        nn.Module.__init__(self)
        ProfuseHubMixin.__init__(self)  # ModelHubMixin has no __init__, but this is safe.

        if not members:
            raise ValueError("EnsembleModel requires at least one member.")

        # Note: members themselves are NOT nn.Module; we don't want to save their weights
        # inside the ensemble. They are referenced via 'source' HF repos / local dirs.
        self._members_all: List[EnsembleMember] = members

        self.label_map: Dict[str, int] = label_map
        self.num_labels: int = len(label_map)

        self.combiner: EnsembleCombiner = combiner or WeightedSumCombiner(normalize_weights=True)
        self.apply_sigmoid: bool = apply_sigmoid

    # ----------------------------
    # Convenience
    # ----------------------------
    @property
    def member_weights(self) -> List[float]:
        return [m.weight for m in self._members_all]

    def _collect_member_scores(
        self,
        protein_input: BatchProteinInput,
        go_input: Optional[BatchGOInput],
    ) -> List[torch.Tensor]:
        scores_list: List[torch.Tensor] = []
        for m in self._members_all:
            scores = m.predict_scores(
                protein_input,
                go_input=go_input,
                label_map=self.label_map,
            )
            scores_list.append(scores)
        return scores_list

    # ----------------------------
    # Forward / predict
    # ----------------------------
    def forward(
        self,
        protein_input: BatchProteinInput,
        go_input: Optional[BatchGOInput] = None,
    ) -> BatchAnnotationOutput:
        member_scores = self._collect_member_scores(protein_input, go_input)
        weights = self.member_weights
        combined_scores = self.combiner(member_scores, weights)
        logits = combined_scores  # may already be probabilities

        return BatchAnnotationOutput(
            logits=logits,
            protein_ids=protein_input.protein_ids,
        )

    def predict(
        self,
        protein_input: BatchProteinInput,
        go_input: Optional[BatchGOInput] = None,
    ) -> BatchAnnotationOutput:
        return self.forward(protein_input, go_input)

    # ----------------------------
    # HF config serialization
    # ----------------------------
    def _member_to_cfg(self, m: EnsembleMember) -> EnsembleMemberConfig:
        if isinstance(m, NeuralEnsembleMember):
            if not m.source:
                raise ValueError(
                    f"Neural member '{m.name}' has no 'source'. Cannot serialize ensemble "
                    "for HF. Please construct it with source='user/model-id' or local path."
                )
            return EnsembleMemberConfig(
                name=m.name,
                kind="neural",
                source=m.source,
                weight=m.weight,
                use_probabilities=m.use_probabilities,
            )

        elif isinstance(m, BaselineEnsembleMember):
            # baseline_cls_path now inferred automatically if baseline instance exists
            if not m.source or not m.baseline_cls_path:
                raise ValueError(
                    f"Baseline member '{m.name}' is missing 'source' or inferable class path. "
                    "Construct BaselineEnsembleMember with an actual baseline instance "
                    "(BLASTBaseline, DIAMONDBaseline, MMseqsBaseline, ...) and a source, "
                    "or ensure config already includes baseline_cls."
                )
            return EnsembleMemberConfig(
                name=m.name,
                kind="baseline",
                source=m.source,
                weight=m.weight,
                use_probabilities=True,   # unused, but kept for schema stability
                baseline_cls=m.baseline_cls_path,
            )

        else:
            raise TypeError(f"Unsupported EnsembleMember type: {type(m)}")


    def to_config_dict(self) -> Dict[str, Any]:
        """
        Called by ProfuseHubMixin._save_pretrained().
        """
        members_cfg = [self._member_to_cfg(m).to_dict() for m in self._members_all]

        if isinstance(self.combiner, WeightedSumCombiner):
            combiner_cfg = {
                "type": "weighted_sum",
                "normalize_weights": self.combiner.normalize_weights,
            }
        else:
            # For now, we only fully support WeightedSumCombiner in HF configs.
            combiner_cfg = {
                "type": self.combiner.__class__.__name__,
            }

        cfg: Dict[str, Any] = {
            "model_key": getattr(self.__class, "model_key", "ensemble"),
            "members": members_cfg,
            "combiner": combiner_cfg,
            "apply_sigmoid": self.apply_sigmoid,
        }
        # label_map is stored separately in label_map.json by ProfuseHubMixin
        return cfg

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "EnsembleModel":
        """
        HF-style reconstruction from config.json (without label_map yet).

        ProfuseHubMixin._from_pretrained() will:
          1) load config.json
          2) call EnsembleModel.from_config_dict(cfg)
          3) load label_map.json and attach model.label_map
          4) load weights (none for ensemble)
        """
        members_cfg_raw = cfg.get("members", [])
        members: List[EnsembleMember] = []

        for mc_raw in members_cfg_raw:
            mc = EnsembleMemberConfig.from_dict(mc_raw)
            if mc.kind == "neural":
                member = NeuralEnsembleMember(
                    name=mc.name,
                    model=None,
                    source=mc.source,
                    weight=mc.weight,
                    use_probabilities=mc.use_probabilities,
                )
            elif mc.kind == "baseline":
                member = BaselineEnsembleMember(
                    name=mc.name,
                    baseline=None,
                    source=mc.source,
                    weight=mc.weight,
                    baseline_cls=mc.baseline_cls,  # comes from config.json
                    id_to_record=None,             # must be set later
                )
            else:
                raise ValueError(f"Unknown member kind '{mc.kind}' in ensemble config.")
            members.append(member)

        comb_cfg = cfg.get("combiner", {"type": "weighted_sum"})
        ctype = comb_cfg.get("type", "weighted_sum")
        if ctype == "weighted_sum":
            combiner = WeightedSumCombiner(
                normalize_weights=comb_cfg.get("normalize_weights", True)
            )
        else:
            raise NotImplementedError(
                f"Combiner type '{ctype}' not yet supported for HF ensembles. "
                f"Use 'weighted_sum' for now."
            )

        # label_map will be attached later by ProfuseHubMixin._from_pretrained
        dummy_label_map: Dict[str, int] = {}

        model = cls(
            members=members,
            label_map=dummy_label_map,
            combiner=combiner,
            apply_sigmoid=cfg.get("apply_sigmoid", False),
        )
        return model

if __name__ == "__main__":
    from profuse.models.ensemble import (
        EnsembleModel,
        NeuralEnsembleMember,
        BaselineEnsembleMember,
    )
    from profuse.models.ensemble import WeightedSumCombiner
    from profuse.models.base_model import BaseModel
    from profuse.models.baselines.alignment_based import AlignmentBasedBaseline

    # Suppose all models share the same label_map (GO term -> index)
    label_map = your_label_map  # Dict[str, int]

    # 1. Deep models (already trained)
    model_a: BaseModel = ...  # e.g. sequence model
    model_b: BaseModel = ...  # e.g. structure model

    member_a = NeuralEnsembleMember("seq_model", model=model_a, weight=0.6)
    member_b = NeuralEnsembleMember("struct_model", model=model_b, weight=0.4)

    # 2. Baseline with records
    alignment_baseline: AlignmentBasedBaseline = ...
    id_to_record = train_dataset.records  # Dict[str, ProteinRecord]
    member_align = BaselineEnsembleMember(
        name="blast_s1",
        baseline=alignment_baseline,
        id_to_record=id_to_record,
        weight=0.8,
    )

    members = [member_a, member_b, member_align]
    combiner = WeightedSumCombiner(normalize_weights=True)

    ensemble = EnsembleModel(
        members=members,
        label_map=label_map,
        combiner=combiner,
        apply_sigmoid=False,  # scores are already probs from Neural members
    )

    # 3. Predict on a batch
    batch: BatchProteinInput = ...
    ensemble_out = ensemble.predict(batch)
    logits = ensemble_out.logits  # [B, num_labels]
