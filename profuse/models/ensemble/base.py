import abc
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Any, Sequence, Union, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dataclasses import is_dataclass
from typing import Any, Dict, List, Optional

from hydra.utils import instantiate
from omegaconf import DictConfig

import torch
import torch.nn as nn
import pandas as pd
from profuse.models.base_model import BaseModel
from profuse.models.baselines.base import Baseline
from profuse.data.dataset import ProteinRecord
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchAnnotationOutput

logger = logging.getLogger(__name__)


# ============================================================
# Triple representation: (protein_id, go_term_id, score)
# ============================================================

@dataclass
class MemberPrediction:
    protein_id: str
    go_term_id: str
    score: float
    member_name: Optional[str] = None


class LabelSpacePolicy(abc.ABC):

    @abc.abstractmethod
    def build_label_space(self, triples: Sequence["MemberPrediction"]):
        """Build or update the label map."""

    @abc.abstractmethod
    def map_triples_to_tensor(
        self,
        triples: Sequence["MemberPrediction"],
        batch_ids: Sequence[str],
        device: torch.device,
    ) -> torch.Tensor:
        """Convert triples → aligned [B, L] tensor."""

    @abc.abstractmethod
    def tensor_to_triples(
        self,
        tensor: torch.Tensor,
        batch_ids: Sequence[str],
    ) -> List["MemberPrediction"]:
        """Convert [B, L] tensor → triples."""

    @property
    @abc.abstractmethod
    def num_labels(self) -> int:
        pass
    

class _BaseLabelSpaceCore(LabelSpacePolicy):
    """
    Contains all shared logic for mapping triples -> tensors and back.
    Subclasses only define how label_map is built.
    """

    def __init__(self):
        self.label_map: Dict[str, int] = {}
        self.idx_to_go: List[str] = []


    @property
    def num_labels(self) -> int:
        return len(self.label_map)

    def _tensor_common(
        self,
        triples: Sequence["MemberPrediction"],
        batch_ids: Sequence[str],
        device: torch.device
    ) -> torch.Tensor:
        """Shared logic of mapping triples -> [B, L]."""
        B = len(batch_ids)
        L = len(self.label_map)
        scores = torch.zeros(B, L, dtype=torch.float32, device=device)

        pid2idx = {pid: i for i, pid in enumerate(batch_ids)}

        for t in triples:
            b = pid2idx.get(t.protein_id)
            l = self.label_map.get(t.go_term_id)
            if b is None or l is None:
                continue
            # max pooling across duplicates
            if t.score > scores[b, l]:
                scores[b, l] = float(t.score)

        return scores

    def _triples_common(
        self,
        tensor: torch.Tensor,
        batch_ids: Sequence[str],
    ) -> List["MemberPrediction"]:
        """Shared logic of decoding tensor -> triples."""
        tensor = tensor.detach().cpu()
        B, L = tensor.shape

        triples = []
        for b, pid in enumerate(batch_ids):
            row = tensor[b]
            for l in range(L):
                go_id = self.idx_to_go[l]
                score = float(row[l].item())
                triples.append(
                    MemberPrediction(
                        protein_id=pid,
                        go_term_id=go_id,
                        score=score,
                    )
                )
        return triples



class GlobalFixedLabelSpace(_BaseLabelSpaceCore):
    """
    Immutable label space (dataset-provided). Required for MetaLearnerCombiner.
    """

    def __init__(self, label_map: Dict[str, int]):
        super().__init__()
        self.label_map = label_map
        self.idx_to_go = [None] * len(label_map)
        for go_id, idx in label_map.items():
            self.idx_to_go[idx] = go_id

    def build_label_space(self, triples):
        # no-op
        pass

    def map_triples_to_tensor(self, triples, batch_ids, device):
        return self._tensor_common(triples, batch_ids, device)

    def tensor_to_triples(self, tensor, batch_ids):
        return self._triples_common(tensor, batch_ids)
    
    def to_config(self):
        return {
            "label_map": self.label_map,
        }


class GlobalDynamicLabelSpace(_BaseLabelSpaceCore):
    """
    A global label map that grows as new GO terms appear.
    """

    def build_label_space(self, triples):
        for t in triples:
            if t.go_term_id not in self.label_map:
                idx = len(self.label_map)
                self.label_map[t.go_term_id] = idx
                self.idx_to_go.append(t.go_term_id)

    def map_triples_to_tensor(self, triples, batch_ids, device):
        return self._tensor_common(triples, batch_ids, device)

    def tensor_to_triples(self, tensor, batch_ids):
        return self._triples_common(tensor, batch_ids)


class BatchLocalLabelSpace(_BaseLabelSpaceCore):
    """
    Every batch defines its own label map.
    """

    def build_label_space(self, triples):
        # reset each batch
        self.label_map = {}
        self.idx_to_go = []
        for t in triples:
            if t.go_term_id not in self.label_map:
                idx = len(self.label_map)
                self.label_map[t.go_term_id] = idx
                self.idx_to_go.append(t.go_term_id)

    def map_triples_to_tensor(self, triples, batch_ids, device):
        return self._tensor_common(triples, batch_ids, device)

    def tensor_to_triples(self, tensor, batch_ids):
        return self._triples_common(tensor, batch_ids)

# ============================================================
# Base Ensemble Member
# ============================================================

class EnsembleMember(nn.Module, abc.ABC):
    """
    Abstract adapter for any model that produces predictions as
    (protein_id, go_term_id, score) triples.

    The ensemble is responsible for mapping these into [B, L] tensors
    using a shared label_map (GO term -> index).
    """

    def __init__(self, name: str, weight: float = 1.0):
        super().__init__()
        self.name = name
        self.weight = float(weight)

    @abc.abstractmethod
    def predict_triples(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
    ) -> List[MemberPrediction]:
        """
        Return a flat list of MemberPrediction triples.

        - protein_id: must be one of the batch protein_ids (or extra, ignored)
        - go_term_id: GO term ID string
        - score: float score (probability, logit, etc.)
        """
        raise NotImplementedError


# ============================================================
# Neural member wrapper (BaseModel → triples)
# ============================================================

class NeuralEnsembleMember(EnsembleMember):
    """
    Wraps a profuse BaseModel that outputs logits for a fixed label order.
    The GO term IDs for the model's label space must be provided
    (or inferred from model.id2label) to map indices to GO term IDs.

    Hydra usage:

      members:
        - _target_: profuse.models.ensemble.NeuralEnsembleMember
          name: esm_fold0
          weight: 1.0
          use_probabilities: true
          id2label: ${paths.go_terms_json}   # e.g. {"GO:0008150": 0, ...} or path to JSON
          model:
            _target_: profuse.models.base_model.BaseModel.load_from_dir
            load_dir: ...
            filename: ...
    """

    def __init__(
        self,
        name: str,
        model: BaseModel,
        *,
        id2label: Optional[Union[str, Dict[str, int]]],
        weight: float = 1.0,
        use_probabilities: bool = True,
    ):
        super().__init__(name=name, weight=weight)
        self.model = model
        self.use_probabilities = use_probabilities
        if id2label is None and hasattr(model, "id2label"):
            self.id2label = model.id2label
        elif id2label is None:
            raise ValueError(
                f"NeuralEnsembleMember '{name}': id2label must be provided if model has no id2label."
            )
        else:
            if isinstance(id2label, str):
                self.id2label = json.load(open(id2label))
            else:
                assert isinstance(id2label, dict)   
                self.id2label = id2label

    def predict_triples(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
    ) -> List[MemberPrediction]:
        self.model.eval()
        with torch.no_grad():
            out: BatchAnnotationOutput = self.model.predict(protein_input, go_input)
            logits = out.logits  # [B, L_internal]

            if self.use_probabilities:
                scores = torch.sigmoid(logits)
            else:
                scores = logits

        scores = scores.detach().cpu()
        triples: List[MemberPrediction] = []
        batch_ids = list(protein_input.protein_ids)


        # Validate dimensions
        if scores.size(1) != len(self.id2label):
            raise ValueError(
                f"{self.name}: scores second dimension {scores.size(1)} "
                f"!= self.model.id2label {len(self.id2label)}"
            )

        for b_idx, pid in enumerate(batch_ids):
            row = scores[b_idx]

            for go_id, l_idx in self.id2label.items():
                s = float(row[l_idx].item())
                triples.append(
                    MemberPrediction(
                        protein_id=pid,
                        go_term_id=go_id,
                        score=s,
                        member_name=self.name,
                    )
                )
        return triples

    def to_config(self):
        return {
            "name": self.name,
            "weight": self.weight,
            "use_probabilities": self.use_probabilities,
            "model": self.model.to_config() if hasattr(self.model, "to_config") else None,
        }

# ============================================================
# Baseline member wrapper (alignment-based baselines → triples)
# ============================================================

class BaselineEnsembleMember(EnsembleMember):
    """
    Wraps a Baseline (e.g., BLAST/DIAMOND/MMseqs-based).

    The Baseline is assumed to produce GO term predictions, optionally
    with scores. We simply forward them as triples; the ensemble will
    map GO term IDs into the shared label space.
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
        self._baseline: Baseline = self._normalize_baseline(baseline)
        self.id_to_record: Dict[str, ProteinRecord] = id_to_record or {}

    # --------------------------
    # Baseline normalization
    # --------------------------
    # TODO: revise to remove hydra and make it consistent with other profuse baseline handling
    @staticmethod
    def _normalize_baseline(baseline: Any) -> Baseline:
        """
        Accept:
          - already-instantiated Baseline
          - Hydra DictConfig
          - dataclass / dict with _target_ pointing to a Baseline impl

        and return a Baseline instance with .predict / .predict_with_scores.
        """

        # 1) Already a runtime Baseline instance
        if hasattr(baseline, "predict") or hasattr(baseline, "predict_with_scores"):
            return baseline  # type: ignore[return-value]

        # 2) Hydra DictConfig
        if isinstance(baseline, DictConfig):
            return instantiate(baseline)

        # 3) Dataclass or plain dict with _target_
        if is_dataclass(baseline) or isinstance(baseline, dict):
            return instantiate(baseline)  # type: ignore[arg-type]

        raise TypeError(
            f"Unsupported baseline type {type(baseline)!r}; "
            "expected a Baseline instance or a Hydra config (DictConfig/dataclass/dict)."
        )

    @property
    def baseline(self) -> Baseline:
        return self._baseline

    def _predict_single(self, protein_id: str, seq: str=None) -> List[MemberPrediction]:
        # TODO: revise this part to make it consistent with other profuse baseline handling
        if seq is not None:
            record = ProteinRecord(uid=protein_id, sequence=seq)
        else:
            record = self.id_to_record.get(protein_id, None)

        # Prefer predict_with_scores if available
        if hasattr(self.baseline, "predict_with_scores"):
            try:
                preds = self.baseline.predict_with_scores(protein_id, record)  # type: ignore[arg-type]
            except TypeError:
                preds = self.baseline.predict_with_scores(protein_id)  # type: ignore[call-arg]
            # preds: Iterable[(go_term_id, score)]
        else:
            try:
                terms = self.baseline.predict(protein_id, record)  # type: ignore[arg-type]
            except TypeError:
                terms = self.baseline.predict(protein_id)  # type: ignore[call-arg]
            # Convert ranking into scores
            preds = [(go, 1.0 / (i + 1)) for i, go in enumerate(terms)]


        triples: List[MemberPrediction] = []
        for go_id, s in preds:
            triples.append(
                MemberPrediction(
                    protein_id=protein_id,
                    go_term_id=str(go_id),
                    score=float(s),
                    member_name=self.name,
                )
            )
        return triples

    def predict_triples(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
    ) -> List[MemberPrediction]:
        triples: List[MemberPrediction] = []
        for pid, seq in zip(protein_input.protein_ids, protein_input.sequences):
            triples.extend(self._predict_single(pid, seq))
        return triples


# ============================================================
# File-based member (triples from file only)
# ============================================================

class FilePredictionEnsembleMember(EnsembleMember):
    """
    Ensemble member that reads predictions from a file only.

    Expected file format (CSV/TSV – delimiter guessed from extension):

        protein_id,go_term_id,score

    Other columns are ignored. Predictions are returned as triples.
    """

    def __init__(
        self,
        name: str,
        filepath: str,
        *,
        weight: float = 1.0,
        delimiter: Optional[str] = None,
    ):
        super().__init__(name=name, weight=weight)
        self.filepath = filepath
        self.delimiter = delimiter
        self._preds = self._load_predictions(filepath, delimiter)



    def _load_predictions(
        self,
        filepath: str,
        delimiter: Optional[str],
    ) -> Dict[str, Dict[str, float]]:

        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(
                f"FilePredictionEnsembleMember: '{filepath}' does not exist."
            )

  
        delim = delimiter if delimiter is not None else ("," if path.suffix.lower() == ".csv" else "\t")

        # Read file
        try:
            df = pd.read_csv(path, sep=delim)
        except Exception as e:
            raise RuntimeError(
                f"Failed to read prediction file '{filepath}' with pandas: {e}"
            )

        required_cols = {"protein_id", "go_term", "score"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"File '{filepath}' must contain columns {required_cols}, missing={missing}"
            )

        num_preds = len(df)
        logger.info(f"Loaded {num_preds} predictions from '{filepath}'")

        # Convert score to float (coerce invalid → NaN → drop)
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        df = df.dropna(subset=["score"])
        logger.info("Droppped %d invalid score rows.", num_preds - len(df))

        return df

    # TODO: not sure if filtering is needed here, but keeping for now
    # predictions file may contain extra proteins
    def predict_triples(
        self,
        protein_input: BatchProteinInput,
        *,
        go_input: Optional[BatchGOInput],
    ) -> List[MemberPrediction]:
        

        # Filter dataframe by batch protein_ids
        batch_ids = set(str(pid) for pid in protein_input.protein_ids)
        df_subset = self._preds[self._preds["protein_id"].isin(batch_ids)]

        # Convert rows → MemberPrediction objects
        return [
            MemberPrediction(
                protein_id=row.protein_id,
                go_term_id=row.go_term,
                score=float(row.score),
            )
            for row in df_subset.itertuples(index=False)
        ]


# ============================================================
# Combiners 
# ============================================================

class EnsembleCombiner(abc.ABC, nn.Module):
    @abc.abstractmethod
    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        raise NotImplementedError


class WeightedSumCombiner(EnsembleCombiner):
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

        member_scores = [s.to(device) for s in member_scores]
        stacked = torch.stack(member_scores, dim=0)  # [M, B, L]
        weights = weights.view(-1, 1, 1)
        return (stacked * weights).sum(dim=0)        # [B, L]
    
    def to_config(self):
        return {
            "normalize_weights": self.normalize_weights,
        }


class MetaLearnerCombiner(EnsembleCombiner):
    """
    Example meta-learner on concatenated member scores.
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
        concatenated = torch.cat(member_scores, dim=1)  # [B, M*L]
        X = concatenated.detach().cpu().numpy()
        proba = self.meta_estimator.predict_proba(X)    # [B, L]
        return torch.from_numpy(proba).to(concatenated.device).float()



class EnsembleModel(nn.Module):
    """
    Ensemble model that:

    - Collects triples from each ensemble member
    - Uses a LabelSpacePolicy to map triples → [B, L] tensors
    - Applies per-member modifiers (noise, thresholds)
    - Combines scores (WeightedSum, MetaLearner, etc.)
    - Optionally converts back to triples
    """

    def __init__(
        self,
        members: List["EnsembleMember"],
        *,
        combiner: "EnsembleCombiner",
        label_space: Optional["LabelSpacePolicy"]= None,
        apply_sigmoid: bool = False,

        # per-member modifiers
        diversity_bonuses: Optional[List[float]] = None,
        confidence_thresholds: Optional[List[float]] = None,
        noise_std: Optional[List[float]] = None,
    ):
        super().__init__()

        if not members:
            raise ValueError("EnsembleModel requires at least one member.")
        if label_space is None:
            label_space = BatchLocalLabelSpace()
        self.label_space = label_space
        self.members = nn.ModuleList(members)
        self.combiner = combiner
        self.apply_sigmoid = apply_sigmoid

        # Broadcast modifiers
        self.diversity_bonuses = self._broadcast(diversity_bonuses, default=0.0)
        self.conf_thresholds = self._broadcast(confidence_thresholds, default=0.0)
        self.noise_std = self._broadcast(noise_std, default=0.0)

    # --------------------------------------------------------
    # Helper: broadcast member-specific scalars
    # --------------------------------------------------------
    def _broadcast(self, value, *, default):
        n = len(self.members)
        if value is None:
            return [default] * n
        if isinstance(value, (float, int)):
            return [float(value)] * n
        if len(value) != n:
            raise ValueError(
                f"Expected {n} member values but got {len(value)}"
            )
        return [float(v) for v in value]

    # --------------------------------------------------------
    @property
    def member_weights(self) -> List[float]:
        """Base weight + diversity bonus."""
        base = [m.weight for m in self.members]
        return [b + d for b, d in zip(base, self.diversity_bonuses)]

    # --------------------------------------------------------
    def _get_device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    # --------------------------------------------------------
    # Per-member score modifiers
    # --------------------------------------------------------
    def _apply_member_effects(self, scores: torch.Tensor, idx: int):
        # noise injection
        std = self.noise_std[idx]
        if std > 0:
            scores = scores + torch.randn_like(scores) * std

        # confidence thresholding
        thr = self.conf_thresholds[idx]
        if thr > 0:
            scores = torch.where(scores >= thr, scores, 0.0)

        return scores

    # --------------------------------------------------------
    # Collect member score tensors (the core of ensemble logic)
    # --------------------------------------------------------
    def _collect_member_scores(
        self,
        protein_input,
        go_input: Optional[Any],
    ) -> List[torch.Tensor]:
        """
        Steps:
        1. Collect triples from ALL members
        2. Update label_space (global dynamic or batch-local)
        3. Map each member's triples to aligned [B, L] scores
        4. Apply member effects (noise, thresholds)
        """

        device = self._get_device()
        batch_ids = list(protein_input.protein_ids)

        # Collect ALL triples from all members
        all_triples_per_member = []
        flat_triples = []

        for idx, member in enumerate(self.members):
            t = member.predict_triples(protein_input, go_input=go_input)
            all_triples_per_member.append(t)
            flat_triples.extend(t)   # for label-space update

        # Update global or batch-local label space 
        self.label_space.build_label_space(flat_triples)
      
        # Map each member's triples to aligned tensor
        tensors = []
        for idx, triples in enumerate(all_triples_per_member):
            scores = self.label_space.map_triples_to_tensor(
                triples, batch_ids, device
            )
            scores = self._apply_member_effects(scores, idx)
            tensors.append(scores)

        return tensors

    def forward(self, protein_input, go_input=None):
        member_scores = self._collect_member_scores(protein_input, go_input)
        combined = self.combiner(member_scores, self.member_weights)

        if self.apply_sigmoid:
            combined = torch.logit(torch.clamp(combined, 1e-6, 1 - 1e-6))

        return combined  # raw [B, L] tensor


    def predict(self, protein_input, go_input=None):
        combined = self.forward(protein_input, go_input)
        batch_ids = list(protein_input.protein_ids)
        return self.label_space.tensor_to_triples(combined, batch_ids)


    def predict_loader(
        self,
        dataloader,
        *,
        go_input: Optional[Any] = None,
        device: Optional[torch.device] = None,
    ) -> List[MemberPrediction]:

        device = device or self._get_device()
        self.eval()
        self.to(device)

        all_triples = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Ensemble prediction"):
                if hasattr(batch, "to"):
                    batch = batch.to(device)

                triples = self.predict(batch, go_input=go_input)
                all_triples.extend(triples)

        return all_triples


    def collect_scores_(
        self,
        dataloader,
        *,
        go_input=None,
        device=None,
    ):
        """
        Returns:
            member_scores_full: list of [N, L] tensors (one per member)
            labels_full: [N, ...]
        """
        device = device or self._get_device()
        self.eval()
        self.to(device)

        num_members = len(self.members)
        per_member_all_batches = [[] for _ in range(num_members)]
        all_labels = []

        with torch.no_grad():
            for batch in dataloader:
                if hasattr(batch, "to"):
                    batch = batch.to(device)

                # full aligned score maps per member
                member_scores = self._collect_member_scores(batch, go_input)

                for m_idx, s in enumerate(member_scores):
                    per_member_all_batches[m_idx].append(s.cpu())

                labels = getattr(batch, "labels", None)
                if labels is None:
                    raise ValueError("Dataset must provide batch.labels for meta-learning.")
                if not isinstance(labels, torch.Tensor):
                    labels = torch.as_tensor(labels)
                all_labels.append(labels.cpu())

        member_scores_full = [
            torch.cat(per_member_all_batches[m], dim=0)
            for m in range(num_members)
        ]
        labels_full = torch.cat(all_labels, dim=0)

        return member_scores_full, labels_full
    
    @classmethod
    def from_config(cls, cfg: dict):
        """
        Instantiate EnsembleModel and all submodules from a pure Python dict.
        """
        # Instantiate label space
        label_space_cfg = cfg.get("label_space")
        label_space = None
        if label_space_cfg is not None:
            label_space = cls._instantiate_from_dict(label_space_cfg)

        # Instantiate combiner
        combiner_cfg = cfg.get("combiner")
        combiner = cls._instantiate_from_dict(combiner_cfg)

        # Instantiate members
        members_cfg = cfg.get("members", [])
        members = [cls._instantiate_from_dict(m) for m in members_cfg]

        # Build model
        return cls(
            members=members,
            label_space=label_space,
            combiner=combiner,
            apply_sigmoid=cfg.get("apply_sigmoid", False),
            diversity_bonuses=cfg.get("diversity_bonuses"),
            confidence_thresholds=cfg.get("confidence_thresholds"),
            noise_std=cfg.get("noise_std"),
        )

    @staticmethod
    def _instantiate_from_dict(cfg: dict):
        """
        Generic utility:
        cfg = {"_target_": "module.Class", <kwargs...>}
        """
        if "_target_" not in cfg:
            raise ValueError("Config entry missing _target_: " + str(cfg))

        target = cfg["_target_"]
        module_name, class_name = target.rsplit(".", 1)

        module = __import__(module_name, fromlist=[class_name])
        cls = getattr(module, class_name)

        # Remaining keys are construction kwargs
        kwargs = {k: v for k, v in cfg.items() if k != "_target_"}
        return cls.from_config(kwargs) if hasattr(cls, "from_config") else cls(**kwargs)


    def to_config(self) -> dict:
        return {
            "_target_": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "apply_sigmoid": self.apply_sigmoid,
            "diversity_bonuses": self.diversity_bonuses,
            "confidence_thresholds": self.conf_thresholds,
            "noise_std": self.noise_std,

            "label_space": (
                self.label_space.to_config()
                if hasattr(self.label_space, "to_config")
                else None
            ),

            "combiner": (
                self.combiner.to_config()
                if hasattr(self.combiner, "to_config")
                else None
            ),

            "members": [
                m.to_config() if hasattr(m, "to_config")
                else None
                for m in self.members
            ],
        }

if __name__ == "__main__":
    # smoke test
    from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline
    baseline = MMSeqs2Baseline(
        db_basename="database",
        work_dir="./models/profuse-cafa5/MFO/mmseqs2_baseline/",
    )
    from profuse.data.dataset_manager import ProteinDatasetManager
    from profuse.data.dataset import ProteinDataset
    logger.info("Running in TRAIN_EVAL mode.")
    mgr = ProteinDatasetManager(
        format="parquet",
        aspect="MFO",
        dataset_name="profuse-cafa5",
        download_if_missing =True,
    )
    mgr.ensure_ready()
    logger.info("Dataset loaded and ready.")

    train_dataset = ProteinDataset.from_records(mgr.get_split_records("train"))

    baseline.train(train_dataset)
    member = BaselineEnsembleMember(
        name="mmseqs2",
        baseline=baseline,
    )

    ensemble = EnsembleModel(
        members=[member, member],
        combiner=WeightedSumCombiner(),
    )

    
    seq = """MSGGGVIRGPAGNNDCRIYVGNLPPDIRTKDIEDVFYKYGAIRDIDLKNRRGGPPFAFVE
    FEDPRDAEDAVYGRDGYDYDGYRLRVEFPRSGRGTGRGGGGGGGGGAPRGRYGPPSRRSE
    NRVVVSGLPPSGSWQDLKDHMREAGDVCYADVYRDGTGVVEFVRKEDMTYAVRKLDNTKF
    RSHEGETAYIRVKVDGPRSPSYGRSRSRSRSRSRSRSRSNSRSRSYSPRRSRGSPRYSPR
    HSRSRSRT""".split()

    seq= ''.join(seq)

    ensemble(protein_input=BatchProteinInput(
        protein_ids=["A6HHW7", "Q67890"],
        sequences=[seq, "GAVLILLLAVAVAFVSG"],
    ))

    print("Smoke test passed.")