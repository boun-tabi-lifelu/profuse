import abc
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Union, Sequence
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

from profuse.models.base_model import BaseModel
from profuse.models.baselines.base import Baseline
from profuse.data.dataset import ProteinRecord
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchAnnotationOutput

logger = logging.getLogger(__name__)


# ============================================================
# Base Ensemble Member abstraction (no HF)
# ============================================================

class EnsembleMember(nn.Module, abc.ABC):
    """
    Abstract adapter for any model that can produce per-label scores
    in a shared label space.

    Hydra will instantiate concrete subclasses like NeuralEnsembleMember
    and pass in the underlying model / baseline object directly.
    """

    def __init__(self, name: str, weight: float = 1.0):
        nn.Module.__init__(self) 
        self.name = name
        self.weight = float(weight)

    @abc.abstractmethod
    def predict_scores(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
        label_map: Optional[Dict[str, int]] = None,
    ) -> torch.Tensor:
        """
        Return tensor of shape [B, L] with scores aligned to label_map
        (or consistent label ordering across all members if label_map is None).
        """
        raise NotImplementedError


# ----------------------------------------------------------------------
# Neural member wrapper (BaseModel)
# ----------------------------------------------------------------------

class NeuralEnsembleMember(EnsembleMember):
    """
    Wraps a profuse BaseModel.

    Hydra usage example:

      members:
        - _target_: profuse.models.ensemble.NeuralEnsembleMember
          name: esm_fold0
          weight: 1.0
          use_probabilities: true
          model:
            _target_: profuse.models.base_model.BaseModel.load_from_dir
            load_dir: ${some_checkpoint_dir}
            filename: "epoch=0-step=123.pt"
    """

    def __init__(
        self,
        name: str,
        model: BaseModel,
        *,
        weight: float = 1.0,
        use_probabilities: bool = True,
    ):
        super().__init__(name=name, weight=weight)
        self.model = model
        self.use_probabilities = use_probabilities

    def predict_scores(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
        label_map: Optional[Dict[str, int]] = None,
    ) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            out: BatchAnnotationOutput = self.model.predict(protein_input, go_input)
            logits = out.logits  # [B, num_labels]

            if self.use_probabilities:
                scores = torch.sigmoid(logits)
            else:
                scores = logits
        return scores


# ----------------------------------------------------------------------
# Baseline member wrapper (for alignment-based baselines, etc.)
# ----------------------------------------------------------------------

class BaselineEnsembleMember(EnsembleMember):
    """
    Wraps a Baseline (e.g., BLAST/DIAMOND/MMseqs-based).

    The Baseline is assumed to produce GO term predictions, which we
    map into a score vector using `label_map`.
    """

    def __init__(
        self,
        name: str,
        baseline: Baseline,
        *,
        weight: float = 1.0,
        id_to_record: Optional[Dict[str, ProteinRecord]] = None,
    ):
        super().__init__(name=name, weight=weight)
        self._baseline: Baseline = baseline
        self.id_to_record: Dict[str, ProteinRecord] = id_to_record or {}

    @property
    def baseline(self) -> Baseline:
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

        # Prefer predict_with_scores if available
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
            # Convert ranking into scores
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
        label_map: Optional[Dict[str, int]] = None,
    ) -> torch.Tensor:
        if label_map is None:
            raise ValueError(
                "BaselineEnsembleMember requires label_map to map GO terms → indices."
            )
        batch_ids = list(protein_input.protein_ids)
        rows = []
        for pid in batch_ids:
            scores = self._scores_for_single(pid, label_map=label_map)
            rows.append(scores.unsqueeze(0))
        if not rows:
            return torch.zeros(0, len(label_map), dtype=torch.float32)
        return torch.cat(rows, dim=0)  # [B, L]


# ============================================================
# Combiners
# ============================================================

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
        #devices = [s.device for s in member_scores]
        device = member_scores[0].device
        weights = torch.tensor(member_weights, dtype=torch.float32, device=device)

        if self.normalize_weights:
            w_sum = weights.sum()
            if w_sum > 0:
                weights = weights / w_sum

        # ensure all scores are on the same device
        member_scores = [s.to(device) for s in member_scores]
        # stack: [M, B, L]
        stacked = torch.stack(member_scores, dim=0)  # [M, B, L]
        weights = weights.view(-1, 1, 1)            # [M, 1, 1]
        combined = (stacked * weights).sum(dim=0)   # [B, L]
        return combined


class MetaLearnerCombiner(EnsembleCombiner):
    """
    Uses an external ML model (e.g., sklearn RandomForestClassifier)
    on top of concatenated member scores.
    """

    def __init__(self, meta_estimator: Any = None, meta_estimator_path: Optional[str] = None):
        super().__init__()
        if meta_estimator is None and meta_estimator_path is not None:
            import joblib
            self.meta_estimator = joblib.load(meta_estimator_path)
        else:
            self.meta_estimator = meta_estimator

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        if not member_scores:
            raise ValueError("MetaLearnerCombiner: no member_scores provided.")

        # Concatenate along feature dimension: [B, M*L]
        concatenated = torch.cat(member_scores, dim=1)  # [B, M*L]

        # sklearn works on CPU / numpy
        X = concatenated.detach().cpu().numpy()
        proba = self.meta_estimator.predict_proba(X)  # [B, L] assumed

        proba_tensor = torch.from_numpy(proba).to(concatenated.device).float()
        return proba_tensor

    def fit(
        self,
        member_scores: List[torch.Tensor],
        y_true: torch.Tensor,
    ) -> None:
        concatenated = torch.cat(member_scores, dim=1)  # [N, M*L]
        X = concatenated.detach().cpu().numpy()
        y = y_true.detach().cpu().numpy()
        self.meta_estimator.fit(X, y)


# ============================================================
# Hydra-friendly EnsembleModel
# ============================================================

class EnsembleModel(nn.Module):
    """
    Hydra / local-checkpoint ensemble.

    - `members`: list of EnsembleMember objects (NeuralEnsembleMember, BaselineEnsembleMember, ...)
      that Hydra will instantiate for you.
    - `label_map`: GO term → index mapping (needed if you use baselines; for pure neural
       ensemble you can set it to None as long as all members agree on label ordering).
    - `combiner`: how to combine member scores (default: weighted sum).
    """

    def __init__(
        self,
        members: List[EnsembleMember],
        label_map: Optional[Dict[str, int]] = None,
        combiner: Optional[EnsembleCombiner] = None,
        apply_sigmoid: bool = False,
        num_workers: int = 0,
    ):
        super().__init__()

        if not members:
            raise ValueError("EnsembleModel requires at least one member.")

        self.members = nn.ModuleList(members)  # register as submodules
        self._members_all: List[EnsembleMember] = list(self.members)
        # self._members_all: List[EnsembleMember] = members
        if label_map is not None:
            if isinstance(label_map, str):
                label_map = json.load(open(label_map))
        self.label_map: Optional[Dict[str, int]] = label_map
        self.num_labels: Optional[int] = len(label_map) if label_map is not None else None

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

    def collect_scores_(
        self,
        dataloader,
        device: torch.device,
        go_input: Optional[BatchGOInput] = None,
    ):
        """
        Collect member scores and labels over the entire dataloader.

        Returns:
            member_scores_full: list of [N, L] tensors (one per member)
            labels_full:        [N, ...] tensor
        """
        num_members = len(self._members_all)
        per_member_scores: List[List[torch.Tensor]] = [[] for _ in range(num_members)]
        all_labels: List[torch.Tensor] = []

        logger.info("Collecting member scores and labels for meta-learner...")
        self.eval()
        self.to(device)

        for batch in dataloader:
            # Move batch to device if possible
            if hasattr(batch, "to"):
                batch = batch.to(device)

            with torch.no_grad():
                # scores_list: list of [B, L] tensors
                scores_list = self._collect_member_scores(
                    protein_input=batch,
                    go_input=go_input,
                )

            labels = getattr(batch, "labels", None)
                
            if labels is None:
                raise ValueError("BatchProteinInput has no 'labels' attribute set.")

            if not isinstance(labels, torch.Tensor):
                # list/np array → tensor
                labels = torch.as_tensor(labels)

            all_labels.append(labels.detach().cpu())

            for i, s in enumerate(scores_list):
                per_member_scores[i].append(s.detach().cpu())

        # Stack along batch dimension to [N, L]
        member_scores_full = [
            torch.cat(per_member_scores[i], dim=0) for i in range(num_members)
        ]
        labels_full = torch.cat(all_labels, dim=0)

        logger.info(
            "Collected meta-training data: %d members, member shapes=%s, labels shape=%s",
            num_members,
            [m.shape for m in member_scores_full],
            labels_full.shape,
        )

        return member_scores_full, labels_full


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
        combined_scores = self.combiner(member_scores, weights)  # [B, L]

        logits = combined_scores
        if self.apply_sigmoid:
            logits = torch.logit(torch.clamp(combined_scores, min=1e-6, max=1 - 1e-6))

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
