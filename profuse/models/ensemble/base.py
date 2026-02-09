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
from typing import Any, Dict, List, Optional, Literal
from hydra.utils import instantiate
from omegaconf import DictConfig

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

from profuse.models.base_model import BaseModel
from profuse.models.baselines.base import Baseline
from profuse.data.dataset import ProteinRecord
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchAnnotationOutput

logger = logging.getLogger(__name__)


UnknownLabelPolicy = Literal["drop", "warn", "error"]

"""
Label space policies and non-common labels
=========================================

Choosing a LabelSpacePolicy:

- GlobalFixedLabelSpace:
    - Use when you have a predefined label set (e.g., CAFA ontology).
    - Non-common labels are allowed only if they are in that set.
    - Any label predicted by a member but not in label_map is dropped
      (configurable via unknown_label_policy: "drop"/"warn"/"error").
    - Required for MetaLearnerCombiner, which assumes a fixed label order.

- GlobalDynamicLabelSpace:
    - Use when you combine heterogeneous models with different output spaces.
    - Label space is the union of all labels ever seen in member predictions.
    - Non-common labels are preserved; members that don't predict them emit zeros.
    - Beware that the label dimension can grow over time.

- BatchLocalLabelSpace:
    - Use when each batch has its own label set (task-adaptive / meta-learning).
    - Label space is recreated per batch; scores across batches are NOT aligned.
    - Non-common labels are preserved within the batch.

In all cases:
    - Non-common labels are represented as columns where only some members
      have non-zero scores.
    - Scores for missing predictions are treated as zeros.
"""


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
    """
    Strategy for mapping between sparse triples and dense [B, L] tensors.

    Concepts
    --------
    - *Label space*: the ordered set of GO term IDs that define columns 0..L-1.
    - *Non-common labels*: GO terms predicted by some members but not others.
    - *Unknown labels*: GO terms that are NOT in this label space (e.g., when using
      a fixed label map and a member predicts something outside of it).

    Required behavior
    -----------------
    - build_label_space(triples):
        Inspects a collection of MemberPrediction objects and initializes or
        updates the internal label_map (GO ID -> column index). How it does that
        (global/union, batch-local, fixed) is up to the subclass.

    - map_triples_to_tensor(triples, batch_ids, device):
        Returns a [B, L] tensor where:
          * B == len(batch_ids)
          * L == num_labels
          * For any triple with (protein_id, go_term_id, score):
              - If go_term_id is in label_map, the corresponding entry is
                updated (e.g., max-pooled) with 'score'.
              - If go_term_id is NOT in label_map, the triple is either:
                  - ignored, or
                  - triggers label-space expansion (dynamic policies),
                as specified by the subclass documentation.

        Non-common labels (predicted by some members but not others) must have a
        dedicated column in the label space if and only if build_label_space()
        decided to include them. Members that never predict that label simply
        contribute zero in that column.

    - tensor_to_triples(tensor, batch_ids):
        Decodes a [B, L] tensor back into a flat list of MemberPrediction with
        the current label_map's order. Implementations SHOULD document whether
        they emit all (protein, label) pairs (dense) or only those above a
        threshold (sparse).
    """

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
    Shared logic for mapping triples -> tensors and back.
    Subclasses define how label_map is built.

    unknown_label_policy:
      - "drop": silently ignore triples whose go_term_id is not in label_map
      - "warn": drop, but log a warning (once, or with a counter)
      - "error": raise a ValueError if any unknown label is encountered
    """

    def __init__(self, unknown_label_policy: UnknownLabelPolicy = "drop"):
        self.label_map: Dict[str, int] = {}
        self.idx_to_go: List[str] = []
        self.unknown_label_policy = unknown_label_policy
        self._unknown_label_seen = False  # to avoid spammy logs


    @property
    def num_labels(self) -> int:
        return len(self.label_map)

    def _tensor_common(
        self,
        triples: Sequence["MemberPrediction"],
        batch_ids: Sequence[str],
        device: torch.device
    ) -> torch.Tensor:
        B = len(batch_ids)
        L = len(self.label_map)
        scores = torch.zeros(B, L, dtype=torch.float32, device=device)

        pid2idx = {pid: i for i, pid in enumerate(batch_ids)}

        for t in triples:
            b = pid2idx.get(t.protein_id)
            l = self.label_map.get(t.go_term_id)

            if b is None:
                # protein not in this batch → ignore
                continue

            if l is None:
                # label not in label_map → handle according to policy
                if self.unknown_label_policy == "drop":
                    continue
                elif self.unknown_label_policy == "warn":
                    if not self._unknown_label_seen:
                        logger.warning(
                            "Unknown label %s encountered; dropping. "
                            "Enable GlobalDynamicLabelSpace or update label_map "
                            "if this is unexpected.",
                            t.go_term_id,
                        )
                        self._unknown_label_seen = True
                    continue
                elif self.unknown_label_policy == "error":
                    raise ValueError(
                        f"Unknown label {t.go_term_id!r} encountered in _tensor_common. "
                        "Use GlobalDynamicLabelSpace or include it in the fixed label_map."
                    )
                else:
                    # defensive fallback
                    continue

            # max pooling across duplicates
            if t.score > scores[b, l]:
                scores[b, l] = float(t.score)

        return scores
    
    def map_triples_to_tensor(self, triples, batch_ids, device):
        return self._tensor_common(triples, batch_ids, device)

    
    def tensor_to_triples(
        self,
        tensor: torch.Tensor,
        batch_ids: Sequence[str],
        *,
        min_score: float = 0.0,
        topk: Optional[int] = None,
    ) -> List["MemberPrediction"]:
        """
        Decode [B, L] back into triples.

        Args:
            min_score: minimum score to emit a triple. Defaults to 0.0 (dense).
            topk: if not None, emit at most topk labels per protein (after
                  applying min_score).

        Returns:
            List of MemberPrediction, possibly sparse depending on arguments.
        """
        tensor = tensor.detach().cpu()
        B, L = tensor.shape
        triples: List[MemberPrediction] = []

        for b, pid in enumerate(batch_ids):
            row = tensor[b]

            if topk is not None:
                # get indices of topk scores above min_score
                vals, idxs = torch.topk(row, k=min(topk, L))
                for score, l in zip(vals.tolist(), idxs.tolist()):
                    if score < min_score:
                        continue
                    triples.append(MemberPrediction(
                        protein_id=pid,
                        go_term_id=self.idx_to_go[l],
                        score=float(score),
                    ))
            else:
                # dense scan with threshold
                for l in range(L):
                    score = float(row[l].item())
                    if score < min_score:
                        continue
                    triples.append(MemberPrediction(
                        protein_id=pid,
                        go_term_id=self.idx_to_go[l],
                        score=score,
                    ))
        return triples


class GlobalFixedLabelSpace(_BaseLabelSpaceCore):
    """
    Immutable label space backed by a precomputed label_map.

    Use when:
      - You need a stable label order across runs (e.g., for a meta-learner).
      - You know the full set of labels in advance (e.g., CAFA label set).

    Behavior:
      - build_label_space(...) is a no-op; label_map never changes.
      - Any triple whose go_term_id is NOT in label_map is *silently ignored*
        by default (see _tensor_common).
      - Non-common labels are only included if they are in the fixed label_map.

    Recommended practice:
      - Precompute label_map from the union of training labels and pass it here.
      - Optionally enable logging of "dropped" labels (see unknown_label_policy
        below) during development.
    """

    def __init__(self, label_map: Dict[str, int], unknown_label_policy: UnknownLabelPolicy = "warn"):
        super().__init__(unknown_label_policy=unknown_label_policy)
        self.label_map = label_map
        self.idx_to_go = [None] * len(label_map)
        for go_id, idx in label_map.items():
            self.idx_to_go[idx] = go_id

    def build_label_space(self, triples):
        # no-op
        pass
    
    def to_config(self):
        return {
            "label_map": self.label_map,
        }


class GlobalDynamicLabelSpace(_BaseLabelSpaceCore):
    """
    Global label space that grows as new GO terms appear in predictions.

    Behavior:
      - On build_label_space(triples), all go_term_id in 'triples' are scanned.
      - Any new go_term_id not in label_map is appended at the end and given a
        new column index.
      - Once a GO term is added, it persists across all later batches.

    This effectively uses the *union of labels predicted by all members over
    time* as the label space. Non-common labels are preserved: if only one
    member ever predicts GO:XXXXXXX, it still gets its own column; other
    members just contribute zeros there.
    """

    def build_label_space(self, triples):
        for t in triples:
            if t.go_term_id not in self.label_map:
                idx = len(self.label_map)
                self.label_map[t.go_term_id] = idx
                self.idx_to_go.append(t.go_term_id)



class BatchLocalLabelSpace(_BaseLabelSpaceCore):    
    """
    Label space that is rebuilt *per batch*.

    Behavior:
      - build_label_space(triples) resets label_map and idx_to_go.
      - The label space is the union of GO terms appearing in 'triples' for
        the current batch only.
      - No label information is carried across batches.

    This is useful for:
      - meta-learning or few-shot setups where each batch/task has its own
        label set.
      - debugging ensembles where you care only about relative behavior within
        a batch.

    Warning:
      - You cannot safely concatenate scores from different batches directly,
        because the label indices may not align across batches.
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

        required_cols = {"protein_id", "go_term_id", "score"}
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
                go_term_id=row.go_term_id,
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


class _BaseWeightedCombiner(EnsembleCombiner):
    """
    Abstract base for weight-aware combiners.

    Handles:
      - stacking member scores,
      - checking shapes,
      - normalizing base weights,
      - ignore_missing + presence_eps,
    then delegates to _combine(stacked, w_eff).
    """

    def __init__(
        self,
        normalize_weights: bool = True,
        ignore_missing: bool = False,
        presence_eps: float = 0.0,
    ):
        super().__init__()
        self.normalize_weights = normalize_weights
        self.ignore_missing = ignore_missing
        self.presence_eps = presence_eps

    def _stack_and_prepare(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ):
        if not member_scores:
            raise ValueError(f"{self.__class__.__name__}: no member_scores provided.")

        device = member_scores[0].device
        member_scores = [s.to(device) for s in member_scores]
        stacked = torch.stack(member_scores, dim=0)  # [M,B,L]
        M, B, L = stacked.shape

        if len(member_weights) != M:
            raise ValueError(
                f"{self.__class__.__name__}: expected {M} member_weights, got {len(member_weights)}"
            )

        base_w = torch.tensor(member_weights, dtype=torch.float32, device=device)

        if self.normalize_weights:
            w_sum = base_w.sum()
            if w_sum > 0:
                base_w = base_w / w_sum

        return stacked, base_w, device

    def _effective_weights(self, stacked: torch.Tensor, base_w: torch.Tensor):
        """
        Turn base scalar weights [M] into effective per-(m,b,l) weights [M,B,L],
        applying ignore_missing / presence_eps if enabled.
        """
        M, B, L = stacked.shape
        base_w_3d = base_w.view(M, 1, 1)  # [M,1,1]

        if not self.ignore_missing or self.presence_eps <= 0.0:
            return base_w_3d

        # mark entries as "present" if |score| > eps (for probs: p>eps)
        mask = (stacked.abs() > self.presence_eps).float()  # [M,B,L]
        return base_w_3d * mask  # zero weight where missing

    @abc.abstractmethod
    def _combine(
        self,
        stacked: torch.Tensor,
        w_eff: torch.Tensor,
    ) -> torch.Tensor:
        """
        Subclass-specific combination logic.

        Args:
            stacked: [M,B,L] tensor of member scores.
            w_eff:   [M,B,L] tensor of effective weights (after normalization
                     and ignore_missing).

        Returns:
            [B,L] combined scores.
        """
        raise NotImplementedError

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        stacked, base_w, device = self._stack_and_prepare(member_scores, member_weights)
        w_eff = self._effective_weights(stacked, base_w)
        return self._combine(stacked, w_eff)

    def to_config(self):
        return {
            "normalize_weights": self.normalize_weights,
            "ignore_missing": self.ignore_missing,
            "presence_eps": self.presence_eps,
        }


class LabelwiseReliabilityLogitCombiner(_BaseWeightedCombiner):
    """
    Label-wise reliability combiner with logit-space averaging.

    Assumes member_scores are probabilities in [0, 1].

    Effective weights per (member m, batch b, label l):

        base_w[m]        : global scalar weight per member
        reliability[m,l] : label-wise reliability (e.g. F1 on val)
        presence mask    : 0/1 depending on ignore_missing / presence_eps

        w_eff[m,b,l] = base_w[m] * reliability[m,l] * presence_mask[m,b,l]

    Then combines in logit space:

        logits_m = log(p_m / (1 - p_m))
        logits_comb[b,l] = sum_m w_eff[m,b,l] * logits_m[b,l] / sum_m w_eff[m,b,l]
        p_comb[b,l] = sigmoid(logits_comb[b,l])

    Where sum_m w_eff[m,b,l] == 0 (no opinions), p_comb[b,l] = 0.5.
    """

    def __init__(
        self,
        reliability: Union[torch.Tensor, np.ndarray, List[List[float]]],
        *,
        normalize_weights: bool = True,
        ignore_missing: bool = False,
        presence_eps: float = 0.0,
    ):
        """
        Args
        ----
        reliability:
            Shape [M, L] matrix of label-wise reliabilities per member.
            Typical source: validation metrics (F1 / AUPR per GO term).

        normalize_weights:
            If True, base member weights are normalized to sum to 1
            BEFORE multiplying by reliability. The final per-(b,l)
            normalization is still done via sum of w_eff[m,b,l].

        ignore_missing:
            If True and presence_eps > 0, scores with |score| <= presence_eps
            are treated as "missing" and their weight is zeroed for that
            (m,b,l). Zeros from members that simply don't predict a label
            can thus be ignored.

        presence_eps:
            Threshold for deciding if a score is "present".
            For probabilities, a tiny >0 value (e.g. 1e-8) means
            "exact zero ≈ missing".
        """
        super().__init__(
            normalize_weights=normalize_weights,
            ignore_missing=ignore_missing,
            presence_eps=presence_eps,
        )

        if isinstance(reliability, torch.Tensor):
            self._reliability = reliability.float()
        else:
            self._reliability = torch.tensor(reliability, dtype=torch.float32)

        if self._reliability.dim() != 2:
            raise ValueError(
                f"reliability must be 2D [M, L], got shape {tuple(self._reliability.shape)}"
            )

    @property
    def reliability(self) -> torch.Tensor:
        return self._reliability

    def _combine(
        self,
        stacked: torch.Tensor,      # [M,B,L] scores
        w_eff_base: torch.Tensor,   # [M,B,L] effective weights from _BaseWeightedCombiner
    ) -> torch.Tensor:
        """
        stacked:   [M,B,L] scores (probabilities)
        w_eff_base:[M,B,L] effective weights = base_w[m] * presence_mask(m,b,l)
                   (already normalized if normalize_weights=True)

        We now inject label-wise reliability [M,L] into the weights and do
        logit-mean with those adjusted weights.
        """
        device = stacked.device
        M, B, L = stacked.shape

        # reliability: [M,L] → [M,1,L] → broadcast to [M,B,L]
        if self._reliability.shape[0] != M:
            raise ValueError(
                f"LabelwiseReliabilityLogitCombiner: reliability rows (M={self._reliability.shape[0]}) "
                f"must match number of members (M={M})"
            )
        if self._reliability.shape[1] != L:
            raise ValueError(
                f"LabelwiseReliabilityLogitCombiner: reliability cols (L={self._reliability.shape[1]}) "
                f"must match number of labels (L={L})"
            )

        reliability = self._reliability.to(device=device)  # [M,L]
        rel_3d = reliability.view(M, 1, L)                 # [M,1,L]

        # Adjust effective weights with label-wise reliability
        w_eff = w_eff_base * rel_3d  # [M,B,L]

        # Convert probabilities → logits
        eps = 1e-6
        p = torch.clamp(stacked, eps, 1.0 - eps)
        logits = torch.log(p / (1.0 - p))  # [M,B,L]

        weighted_logits = logits * w_eff   # [M,B,L]
        denom = w_eff.sum(dim=0)           # [B,L]
        denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))

        mean_logits = weighted_logits.sum(dim=0) / denom_safe  # [B,L]
        # Where denom == 0 (no opinions), use logit(0.5) = 0
        mean_logits = torch.where(
            denom > 0,
            mean_logits,
            torch.zeros_like(mean_logits),
        )
        return torch.sigmoid(mean_logits)

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        # Use _BaseWeightedCombiner to handle stacking & base weights
        stacked, base_w, device = self._stack_and_prepare(member_scores, member_weights)
        w_eff_base = self._effective_weights(stacked, base_w)
        return self._combine(stacked, w_eff_base)

    def to_config(self):
        # You probably don't want to serialize the whole reliability matrix in config.
        # Instead, store a path or a key. Here we just indicate the class + flags.
        return {
            "_target_": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "normalize_weights": self.normalize_weights,
            "ignore_missing": self.ignore_missing,
            "presence_eps": self.presence_eps,
            # e.g., you could add "reliability_path" here and load it in __init__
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

class WeightedSumCombiner(_BaseWeightedCombiner):
    """
    Weighted sum / mean combiner.

    - With normalize_weights=True:
        behaves like a weighted mean in score space (old behavior).
    - With normalize_weights=False:
        behaves like a weighted sum.

    ignore_missing + presence_eps:
        If enabled, members whose |score| <= presence_eps for a label
        do not contribute weight to that (b,l) entry.
    """

    def _combine(
        self,
        stacked: torch.Tensor,
        w_eff: torch.Tensor,
    ) -> torch.Tensor:
        # [M,B,L] * [M,B,L] -> [M,B,L]
        weighted = stacked * w_eff
        combined = weighted.sum(dim=0)  # [B,L]

        if not self.normalize_weights:
            # Already a true weighted sum
            return combined

        # For normalized weights, w_eff.sum(dim=0) ~ 1 on present entries.
        # But with ignore_missing, some entries can have sum<1 → renormalize.
        denom = w_eff.sum(dim=0)  # [B,L]
        denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        combined = combined / denom_safe
        combined = torch.where(denom > 0, combined, torch.zeros_like(combined))
        return combined

    def to_config(self):
        cfg = super().to_config()
        cfg["_target_"] = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return cfg

class LogitMeanCombiner(_BaseWeightedCombiner):
    """
    Weighted mean in logit space.

    Assumes member_scores are probabilities in [0,1] and does:

        logits_m = log(p_m / (1 - p_m))
        logits_comb = ∑_m w_eff(m,b,l) * logits_m
                      / ∑_m w_eff(m,b,l)
        p_comb = sigmoid(logits_comb)

    This respects strong opinions more than a simple mean in prob space.
    """

    def __init__(
        self,
        normalize_weights: bool = True,
        ignore_missing: bool = False,
        presence_eps: float = 0.0,
    ):
        super().__init__(
            normalize_weights=normalize_weights,
            ignore_missing=ignore_missing,
            presence_eps=presence_eps,
        )

    def _combine(
        self,
        stacked: torch.Tensor,
        w_eff: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        p = torch.clamp(stacked, eps, 1.0 - eps)
        logits = torch.log(p / (1.0 - p))  # [M,B,L]

        weighted_logits = logits * w_eff
        denom = w_eff.sum(dim=0)  # [B,L]
        denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))

        mean_logits = weighted_logits.sum(dim=0) / denom_safe
        # Where denom == 0 (no opinions) → logit(0.5) = 0
        mean_logits = torch.where(
            denom > 0,
            mean_logits,
            torch.zeros_like(mean_logits),
        )
        return torch.sigmoid(mean_logits)

    def to_config(self):
        cfg = super().to_config()
        cfg["_target_"] = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return cfg

class NoisyORCombiner(_BaseWeightedCombiner):
    """
    Noisy-OR combiner for probabilities.

    Assumes member_scores are probabilities in [0,1].

    For each (b,l):

        p_comb = 1 - ∏_m (1 - p_m)^{w_eff(m,b,l)}

    If w_eff(m,b,l) == 0 (e.g., missing), that member has no effect.
    """

    def __init__(
        self,
        normalize_weights: bool = False,  # weights are exponents, not convex
        ignore_missing: bool = True,
        presence_eps: float = 0.0,
        temperature: float = 1.0,
    ):
        super().__init__(
            normalize_weights=normalize_weights,
            ignore_missing=ignore_missing,
            presence_eps=presence_eps,
        )
        self.temperature = float(temperature)

    def _combine(
        self,
        stacked: torch.Tensor,
        w_eff: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        p = torch.clamp(stacked, eps, 1.0 - eps)

        # Optional sharpening / smoothing in logit space
        if self.temperature != 1.0:
            logits = torch.log(p / (1.0 - p))
            logits = logits / self.temperature
            p = torch.sigmoid(logits)

        # Noisy-OR: 1 - ∏_m (1 - p_m)^{w_eff}
        p_not = (1.0 - p) ** w_eff       # [M,B,L]
        p_comb = 1.0 - p_not.prod(dim=0) # [B,L]
        return p_comb

    def to_config(self):
        cfg = super().to_config()
        cfg["temperature"] = self.temperature
        cfg["_target_"] = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return cfg

class MaxCombiner(EnsembleCombiner):
    """
    Elementwise max over members.

        combined[b,l] = max_m scores[m,b,l]

    If ignore_missing=True and presence_eps>0, entries with |score|<=eps
    are treated as missing and ignored; if *all* are missing, result is 0.
    """

    def __init__(
        self,
        ignore_missing: bool = False,
        presence_eps: float = 0.0,
    ):
        super().__init__()
        self.ignore_missing = ignore_missing
        self.presence_eps = presence_eps

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],  # ignored
    ) -> torch.Tensor:
        if not member_scores:
            raise ValueError("MaxCombiner: no member_scores provided.")
        device = member_scores[0].device
        stacked = torch.stack([s.to(device) for s in member_scores], dim=0)  # [M,B,L]

        if not self.ignore_missing or self.presence_eps <= 0.0:
            return stacked.max(dim=0).values

        mask = (stacked.abs() > self.presence_eps)
        # Very negative sentinel for missing
        sentinel = torch.full_like(stacked, -1e9)
        masked_vals = torch.where(mask, stacked, sentinel)
        max_vals, _ = masked_vals.max(dim=0)  # [B,L]
        # If all missing → max of sentinel → treat as 0
        any_present = mask.any(dim=0)
        max_vals = torch.where(any_present, max_vals, torch.zeros_like(max_vals))
        return max_vals

    def to_config(self):
        return {
            "_target_": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "ignore_missing": self.ignore_missing,
            "presence_eps": self.presence_eps,
        }


class PrimaryFirstCombiner(EnsembleCombiner):
    """
    Primary-first combiner (also known as Diamond-First).

    Uses the primary member's predictions when available and falls back to
    secondary member(s) only when primary is missing.

    This is designed to preserve high-precision predictions from a primary model
    (e.g., Diamond homology-based) while using a secondary model (e.g., DeepGOPlus)
    only to fill gaps for proteins without primary predictions.

    For M members, member[0] is treated as PRIMARY, and member[1:] are secondary.

    Logic is applied at the protein (batch element) level:

        For each batch element b (i.e., protein):
            if any_l primary_scores[b, l] > presence_eps:
                # primary is considered "present" for this protein
                combined[b, :] = primary_scores[b, :]  # ignore all secondary members
            else:
                # primary is "missing" for this protein
                combined[b, :] = max/mean over secondary members (optionally
                    filtered by secondary_threshold, depending on mode)

    Note: this is *not* per-(batch, label) gating; the presence of any primary
    label above presence_eps for a protein causes the full primary prediction
    vector for that protein to be used.
    """

    def __init__(
        self,
        presence_eps: float = 0.01,
        secondary_threshold: float = 0.1,
        secondary_mode: str = "max",  # "max" or "mean"
    ):
        """
        Args:
            presence_eps: Threshold for considering primary prediction as "present".
                          If primary score > presence_eps, use primary; else use secondary.
            secondary_threshold: Minimum score threshold for secondary predictions.
                                 Secondary scores below this are treated as 0.
            secondary_mode: How to combine multiple secondary members: "max" or "mean".
        """
        super().__init__()
        self.presence_eps = presence_eps
        self.secondary_threshold = secondary_threshold
        self.secondary_mode = secondary_mode

    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
    ) -> torch.Tensor:
        if not member_scores:
            raise ValueError("PrimaryFirstCombiner: no member_scores provided.")
        
        if len(member_scores) < 2:
            # Only one member, just return it
            return member_scores[0]
        
        device = member_scores[0].device
        
        # Primary is first member (e.g., Diamond)
        primary = member_scores[0].to(device)  # [B, L]
        
        # Secondary members (e.g., DeepGOPlus)
        secondary_list = [s.to(device) for s in member_scores[1:]]
        
        # Apply threshold to secondary predictions
        secondary_thresholded = []
        for s in secondary_list:
            s_thresh = torch.where(s > self.secondary_threshold, s, torch.zeros_like(s))
            secondary_thresholded.append(s_thresh)
        
        # Combine secondary members
        if len(secondary_thresholded) == 1:
            secondary = secondary_thresholded[0]
        else:
            stacked_secondary = torch.stack(secondary_thresholded, dim=0)  # [M-1, B, L]
            if self.secondary_mode == "max":
                secondary = stacked_secondary.max(dim=0).values
            else:  # mean
                secondary = stacked_secondary.mean(dim=0)
        
        # Primary-first logic:
        # Check presence at PROTEIN level (max score across all labels)
        # If primary has ANY prediction > eps for a protein, use primary for ALL labels
        # (meaning missing labels = 0).
        # Only fall back to secondary if primary is completely silent for the protein.
        
        # [B, L] -> [B, 1]
        primary_max_per_protein = primary.max(dim=1, keepdim=True).values
        primary_present_protein = primary_max_per_protein > self.presence_eps
        
        # Broadcast [B, 1] -> [B, L]
        combined = torch.where(primary_present_protein, primary, secondary)
        
        return combined

    def to_config(self):
        return {
            "_target_": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "presence_eps": self.presence_eps,
            "secondary_threshold": self.secondary_threshold,
            "secondary_mode": self.secondary_mode,
        }


# Alias for clarity when using with Diamond + DeepGOPlus
DiamondFirstCombiner = PrimaryFirstCombiner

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

            scores_ = self._apply_member_effects(scores, idx)
            tensors.append(scores_)

        return tensors

    def forward(self, protein_input, go_input=None):
        member_scores = self._collect_member_scores(protein_input, go_input)
        combined = self.combiner(member_scores, self.member_weights)
           
        if self.apply_sigmoid:
            combined = torch.logit(torch.clamp(combined, 1e-6, 1 - 1e-6))

        return combined  # raw [B, L] tensor


    def predict(self, protein_input, go_input=None, min_score: float = 0.0, topk: Optional[int] = None):
        combined = self.forward(protein_input, go_input)
        batch_ids = list(protein_input.protein_ids)
        return self.label_space.tensor_to_triples(combined, batch_ids, min_score=min_score, topk=topk)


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

    # Two members, 2 proteins, 1 label
    # m0 confident, m1 "missing or low" for first protein
    m0 = torch.tensor([[0.9], [0.1]])   # new_esm1b
    m1 = torch.tensor([[0.0], [0.5]])   # old_esm1b
    member_scores = [m0, m1]
    member_weights = [1.0, 1.0]

    print("Member 0:\n", m0)
    print("Member 1:\n", m1)

    # 1) WeightedSumCombiner, behaves like prob mean (old behavior)
    comb_mean = WeightedSumCombiner(
        normalize_weights=True,
        ignore_missing=False,
    )
    print("\nWeightedSumCombiner (mean, ignore_missing=False):")
    print(comb_mean(member_scores, member_weights))  # ~ [[0.45], [0.3]]

    # 2) WeightedSumCombiner, but treat zero as missing
    comb_mean_ign = WeightedSumCombiner(
        normalize_weights=True,
        ignore_missing=True,
        presence_eps=1e-8,
    )
    print("\nWeightedSumCombiner (mean, ignore_missing=True):")
    print(comb_mean_ign(member_scores, member_weights))
    # protein 0 ~ 0.9 (only m0 counts), protein 1 ~ 0.3

    # 3) LogitMeanCombiner (probabilities)
    comb_logit = LogitMeanCombiner(
        normalize_weights=True,
        ignore_missing=True,
        presence_eps=1e-8,
    )
    print("\nLogitMeanCombiner (ignore_missing=True):")
    print(comb_logit(member_scores, member_weights))

    # 4) NoisyORCombiner
    comb_noisy = NoisyORCombiner(
        ignore_missing=True,
        presence_eps=1e-8,
    )
    print("\nNoisyORCombiner (ignore_missing=True):")
    print(comb_noisy(member_scores, member_weights))

    # 5) MaxCombiner
    comb_max = MaxCombiner(ignore_missing=True, presence_eps=1e-8)
    print("\nMaxCombiner (ignore_missing=True):")
    print(comb_max(member_scores, member_weights))

        # Member 0: good at label 0, mediocre at label 1
    m0 = torch.tensor([
        [0.9, 0.3],   # protein 0
        [0.8, 0.4],   # protein 1
    ])

    # Member 1: mediocre at both
    m1 = torch.tensor([
        [0.6, 0.5],
        [0.5, 0.6],
    ])

    # Member 2: good at label 1, bad at label 0
    m2 = torch.tensor([
        [0.2, 0.9],
        [0.3, 0.95],
    ])

    member_scores = [m0, m1, m2]
    member_weights = [1.0, 1.0, 1.0]  # equal global weights

    # Reliability matrix per member per label: [M=3, L=2]
    # - member 0 is very reliable on label 0, weak on label 1
    # - member 1 is mediocre everywhere
    # - member 2 is weak on label 0, very reliable on label 1
    reliability = [
        [0.9, 0.2],   # member 0
        [0.5, 0.5],   # member 1
        [0.2, 0.9],   # member 2
    ]

    print("Member scores:")
    for i, s in enumerate(member_scores):
        print(f"Member {i}:\n{s}\n")

    comb = LabelwiseReliabilityLogitCombiner(
        reliability=reliability,
        normalize_weights=True,
        ignore_missing=True,
        presence_eps=1e-8,
    )

    combined = comb(member_scores, member_weights)
    print("Combined scores (LabelwiseReliabilityLogitCombiner):")
    print(combined)