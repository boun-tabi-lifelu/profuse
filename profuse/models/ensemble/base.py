"""
Ensemble prediction system for combining multiple protein function annotation models.

Architecture
============
The system has four layers, each with a single responsibility:

1. **Members** produce raw (protein_id, go_term_id, score) triples.
   ``EnsembleMember`` → ``NeuralEnsembleMember``, ``BaselineEnsembleMember``,
   ``FilePredictionEnsembleMember``.

2. **Label-space policies** align heterogeneous triples into dense [B, L] tensors.
   ``LabelSpacePolicy`` → ``GlobalFixedLabelSpace``, ``GlobalDynamicLabelSpace``,
   ``BatchLocalLabelSpace``.

3. **Weight resolvers** decide *who gets a say*:  effective per-member weights
   computed from member **names** and base weights.
   ``WeightResolver`` → ``DefaultWeightResolver``, ``AlphaWeightResolver``,
   ``PrimaryFallbackWeightResolver``.

4. **Combiners** perform the mathematical aggregation (*how they are merged*).
   ``EnsembleCombiner`` → ``WeightedSumCombiner``, ``LogitMeanCombiner``,
   ``NoisyORCombiner``, ``MaxCombiner``, ``LabelwiseReliabilityLogitCombiner``,
   ``MetaLearnerCombiner``.

Scenario Quick-Reference
========================
+--------------------+---------------------+----------------------------------------------+-------------------+
| Scenario           | Combiner            | Weight Resolver                              | Key Config        |
+====================+=====================+==============================================+===================+
| Homology-first     | WeightedSumCombiner | PrimaryFallbackWeightResolver("diamond")     | —                 |
| Independent evid.  | NoisyORCombiner     | DefaultWeightResolver                        | ignore_missing    |
| Expert voting      | WeightedSumCombiner | DefaultWeightResolver(normalize=True)        | normalize_weights |
| Conflict resolut.  | LogitMeanCombiner   | DefaultWeightResolver(normalize=True)        | normalize_weights |
| Discovery/Recall   | MaxCombiner         | (N/A)                                        | ignore_missing    |
| Alpha-weighting    | WeightedSumCombiner | AlphaWeightResolver(alpha_map={…})           | —                 |
| DeepGOPlus         | WeightedSumCombiner | AlphaWeightResolver({"diamond": α,           | ignore_missing=F  |
|                    |                     |                      "cnn": 1 − α})          | normalize=F       |
+--------------------+---------------------+----------------------------------------------+-------------------+

DeepGOPlus (Kulmanov & Hoehndorf, 2020) scores ``α·diamond + (1 − α)·cnn`` with a
missing DIAMOND score counted as 0. ``ignore_missing=True`` would instead give a term
with no DIAMOND support the full CNN score (weights renormalised per label).
"""



import abc
import inspect
import json
import logging
from dataclasses import dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from profuse.data.dataset import ProteinRecord
from profuse.models.base_model import BaseModel
from profuse.models.baselines.base import Baseline
from profuse.models.schema.inputs import BatchGOInput, BatchProteinInput
from profuse.models.schema.outputs import BatchAnnotationOutput

logger = logging.getLogger(__name__)

UnknownLabelPolicy = Literal["drop", "warn", "error"]


def _accepts_label_ids(fn) -> bool:
    """True if ``fn`` takes a ``label_ids`` keyword (resolvers/combiners written
    before it was added keep their three-argument signature)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "label_ids" or p.kind is p.VAR_KEYWORD for p in params)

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
    """One (protein, GO-term, score) triple emitted by an ensemble member."""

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
    def num_labels(self) -> int: ...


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
        if unknown_label_policy not in {"drop", "warn", "error"}:
            raise ValueError(
                "unknown_label_policy must be one of 'drop', 'warn', or 'error'."
            )
        self.label_map: Dict[str, int] = {}
        self.idx_to_go: List[str] = []
        self.unknown_label_policy = unknown_label_policy
        self._warned = False

    @property
    def num_labels(self) -> int:
        return len(self.label_map)

    # ── triples → tensor ──────────────────────────────────────

    def map_triples_to_tensor(self, triples, batch_ids, device):
        B, L = len(batch_ids), len(self.label_map)
        pid2idx = {pid: i for i, pid in enumerate(batch_ids)}

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        for t in triples:
            b = pid2idx.get(t.protein_id)
            if b is None:
                continue
            l = self.label_map.get(t.go_term_id)
            if l is None:
                if self.unknown_label_policy == "error":
                    raise ValueError(
                        f"Unknown label {t.go_term_id!r} encountered in _tensor_common. "
                        "Use GlobalDynamicLabelSpace or include it in the fixed label_map."
                    )
                if self.unknown_label_policy == "warn" and not self._warned:
                    logger.warning("Unknown label %s encountered; dropping.", t.go_term_id)
                    self._warned = True
                continue
            rows.append(b)
            cols.append(l)
            vals.append(float(t.score))

        scores = torch.zeros(B * L, dtype=torch.float32)
        if rows:
            # Duplicate (protein, label) triples keep the max score; include_self=False
            # so a lone negative score (e.g. a logit) is not clipped to the zero fill.
            flat = torch.tensor(rows, dtype=torch.long) * L + torch.tensor(cols, dtype=torch.long)
            scores.scatter_reduce_(
                0, flat, torch.tensor(vals, dtype=torch.float32), reduce="amax", include_self=False
            )
        return scores.view(B, L).to(device)

    # ── tensor → triples ──────────────────────────────────────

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
        if topk is not None:
            # per row: topk scores (descending), then the min_score filter
            vals, cols = torch.topk(tensor, k=min(topk, L), dim=1)
            keep = vals >= min_score
            rows = torch.arange(B).unsqueeze(1).expand_as(cols)[keep]
            cols, vals = cols[keep], vals[keep]
        else:
            # dense scan with threshold, row-major (protein, then label index)
            rows, cols = (tensor >= min_score).nonzero(as_tuple=True)
            vals = tensor[rows, cols]
        idx_to_go = self.idx_to_go
        return [
            MemberPrediction(batch_ids[b], idx_to_go[l], s)
            for b, l, s in zip(rows.tolist(), cols.tolist(), vals.tolist())
        ]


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

    def __init__(
        self,
        label_map: Union[str, Path, Dict[str, int]],
        unknown_label_policy: UnknownLabelPolicy = "warn",
    ):
        super().__init__(unknown_label_policy=unknown_label_policy)
        self.label_map = self._load_label_map(label_map)
        self.idx_to_go = [""] * len(self.label_map)
        for go_id, idx in self.label_map.items():
            self.idx_to_go[idx] = go_id

    def build_label_space(self, triples):
        pass  # no-op

    @staticmethod
    def _load_label_map(label_map: Union[str, Path, Dict[str, int]]) -> Dict[str, int]:
        if isinstance(label_map, (str, Path)):
            with open(label_map) as f:
                label_map = json.load(f)
        if not isinstance(label_map, dict):
            raise TypeError("label_map must be a dict or path to a JSON dict.")

        normalized: Dict[str, int] = {}
        used_indices = set()
        for go_id, idx in label_map.items():
            try:
                int_idx = int(idx)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Label index for {go_id!r} must be an integer.") from exc
            if int_idx < 0:
                raise ValueError(f"Label index for {go_id!r} must be non-negative.")
            if int_idx in used_indices:
                raise ValueError(f"Duplicate label index {int_idx} in label_map.")
            used_indices.add(int_idx)
            normalized[str(go_id)] = int_idx

        expected = list(range(len(normalized)))
        actual = sorted(normalized.values())
        if actual != expected:
            raise ValueError(
                f"label_map indices must be contiguous 0..{len(normalized) - 1}; got {actual}."
            )
        return normalized

    def to_config(self):
        return {
            "_target_": f"{__name__}.GlobalFixedLabelSpace",
            "label_map": self.label_map,
            "unknown_label_policy": self.unknown_label_policy,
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
                self.label_map[t.go_term_id] = len(self.label_map)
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
        self.label_map, self.idx_to_go = {}, []
        for t in triples:
            if t.go_term_id not in self.label_map:
                self.label_map[t.go_term_id] = len(self.label_map)
                self.idx_to_go.append(t.go_term_id)


# ════════════════════════════════════════════════════════════════
# Ensemble members
# ════════════════════════════════════════════════════════════════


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
    ) -> List[MemberPrediction]: ...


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
            self.id2label = self._normalize_label_mapping(model.id2label)
        elif id2label is None:
            raise ValueError(f"NeuralEnsembleMember '{name}': id2label required.")
        elif isinstance(id2label, str):
            with open(id2label) as f:
                self.id2label = self._normalize_label_mapping(json.load(f))
        else:
            self.id2label = self._normalize_label_mapping(id2label)

    @staticmethod
    def _is_int_like(value: Any) -> bool:
        try:
            int(value)
        except (TypeError, ValueError):
            return False
        return True

    @classmethod
    def _normalize_label_mapping(cls, mapping: Dict[Any, Any]) -> Dict[str, int]:
        """
        Accept either GO -> index or index -> GO mappings and normalize to GO -> index.
        BaseModel.id2label uses index -> GO, while older ensemble configs pass GO -> index.
        """
        if not isinstance(mapping, dict):
            raise TypeError("id2label must be a dict or path to a JSON dict.")
        if not mapping:
            return {}

        keys_are_int = all(cls._is_int_like(k) for k in mapping)
        values_are_int = all(cls._is_int_like(v) for v in mapping.values())

        if values_are_int and not keys_are_int:
            normalized = {str(go_id): int(idx) for go_id, idx in mapping.items()}
        elif keys_are_int and not values_are_int:
            normalized = {str(go_id): int(idx) for idx, go_id in mapping.items()}
        else:
            raise ValueError(
                "id2label must be either a GO->index mapping or an index->GO mapping."
            )

        expected = list(range(len(normalized)))
        actual = sorted(normalized.values())
        if actual != expected:
            raise ValueError(
                f"id2label indices must be contiguous 0..{len(normalized) - 1}; got {actual}."
            )
        return normalized

    def predict_triples(self, protein_input, *, go_input=None):
        self.model.eval()
        with torch.no_grad():
            out: BatchAnnotationOutput = self.model.predict(protein_input, go_input)
            scores = torch.sigmoid(out.logits) if self.use_probabilities else out.logits
        scores = scores.detach().cpu()
        if scores.size(1) != len(self.id2label):
            raise ValueError(
                f"{self.name}: logits dim {scores.size(1)} != id2label len {len(self.id2label)}"
            )
        triples: List[MemberPrediction] = []
        for b, pid in enumerate(protein_input.protein_ids):
            for go_id, l in self.id2label.items():
                triples.append(MemberPrediction(pid, go_id, float(scores[b, l]), self.name))
        return triples

    def to_config(self):
        return {
            "_target_": f"{__name__}.NeuralEnsembleMember",
            "name": self.name,
            "weight": self.weight,
            "use_probabilities": self.use_probabilities,
            "id2label": self.id2label,
            "model": self.model.to_config() if hasattr(self.model, "to_config") else None,
        }

    @property
    def expected_feature_key(self) -> Optional[str]:
        """The feature_key this member's encoder expects, if applicable."""
        enc = getattr(self.model, 'protein_encoder', None)
        return getattr(enc, 'feature_key', None)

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
        if isinstance(baseline, (DictConfig, dict)) or is_dataclass(baseline):
            return instantiate(baseline)
        raise TypeError(f"Unsupported baseline type {type(baseline)!r}")

    @property
    def baseline(self) -> Baseline:
        return self._baseline

    def _record(self, protein_id: str, seq: Optional[str]) -> Optional[ProteinRecord]:
        if seq is not None:
            return ProteinRecord(uid=protein_id, sequence=seq)
        return self.id_to_record.get(protein_id)

    def _predict_single(self, protein_id: str, seq: str = None) -> List[MemberPrediction]:
        record = self._record(protein_id, seq)
        if hasattr(self.baseline, "predict_with_scores"):
            try:
                preds = self.baseline.predict_with_scores(protein_id, record)
            except TypeError:
                preds = self.baseline.predict_with_scores(protein_id)
        else:
            try:
                terms = self.baseline.predict(protein_id, record)
            except TypeError:
                terms = self.baseline.predict(protein_id)
            preds = [(go, 1.0 / (i + 1)) for i, go in enumerate(terms)]
        return [
            MemberPrediction(protein_id, str(go), float(s), self.name)
            for go, s in preds
        ]

    def predict_triples(self, protein_input, *, go_input=None):
        triples: List[MemberPrediction] = []
        protein_ids = list(protein_input.protein_ids or [])
        sequences = protein_input.sequences
        if sequences is None:
            sequences = [None] * len(protein_ids)
        if len(sequences) != len(protein_ids):
            raise ValueError(
                f"{self.name}: sequences length {len(sequences)} != protein_ids length {len(protein_ids)}"
            )
        if hasattr(self.baseline, "predict_batch_with_scores"):
            # One search for the whole batch (alignment baselines otherwise launch
            # the aligner once per protein).
            items = []
            for pid, seq in zip(protein_ids, sequences):
                record = self._record(pid, seq)
                if record is not None and record.sequence:
                    items.append((pid, record))
            uid_to_pid = {record.uid: pid for pid, record in items}
            return [
                MemberPrediction(uid_to_pid.get(uid, uid), str(go), float(s), self.name)
                for uid, go, s in self.baseline.predict_batch_with_scores(items)
            ]
        for pid, seq in zip(protein_ids, sequences):
            triples.extend(self._predict_single(pid, seq))
        return triples


class FilePredictionEnsembleMember(EnsembleMember):
    """
    Ensemble member that reads predictions from a file only.

    Expected file format (CSV/TSV – delimiter guessed from extension):

        protein_id,go_term_id,score

    Other columns are ignored. Predictions are returned as triples.
    """

    def __init__(self, name: str, filepath: str, *, weight: float = 1.0, delimiter: str = None):
        super().__init__(name=name, weight=weight)
        self.filepath = filepath
        self.delimiter = delimiter
        self._preds = self._load(filepath, delimiter)
        self._df = self._preds
        # Row positions per protein, built once: a batch lookup is then O(batch rows)
        # instead of a scan of the whole file.
        self._rows_by_protein = self._preds.groupby("protein_id", sort=False).indices
        self._go_ids = self._preds["go_term_id"].to_numpy(dtype=object)
        self._scores = self._preds["score"].to_numpy(dtype=np.float64)

    @staticmethod
    def _load(filepath: str, delimiter: Optional[str]) -> pd.DataFrame:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(
                f"FilePredictionEnsembleMember: '{filepath}' does not exist."
            )
        delim = delimiter or ("," if path.suffix.lower() == ".csv" else "\t")
        df = pd.read_csv(
            path,
            sep=delim,
            dtype={"protein_id": "string", "go_term_id": "string"},
        )
        missing = {"protein_id", "go_term_id", "score"} - set(df.columns)
        if missing:
            required = {"protein_id", "go_term_id", "score"}
            raise ValueError(
                f"File '{filepath}' must contain columns {required}, missing={missing}"
            )
        n = len(df)
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        df = df.dropna(subset=["protein_id", "go_term_id", "score"])
        df["protein_id"] = df["protein_id"].astype(str)
        df["go_term_id"] = df["go_term_id"].astype(str)
        logger.info("Loaded %d predictions from '%s' (%d invalid dropped).", n, filepath, n - len(df))
        return df

    def predict_triples(self, protein_input, *, go_input=None):
        triples: List[MemberPrediction] = []
        for pid in dict.fromkeys(str(p) for p in protein_input.protein_ids):
            rows = self._rows_by_protein.get(pid)
            if rows is None:
                continue
            triples.extend(
                MemberPrediction(pid, go, s, self.name)
                for go, s in zip(self._go_ids[rows].tolist(), self._scores[rows].tolist())
            )
        return triples

    def to_config(self):
        return {
            "_target_": f"{__name__}.FilePredictionEnsembleMember",
            "name": self.name,
            "filepath": self.filepath,
            "weight": self.weight,
            "delimiter": self.delimiter,
        }


# ════════════════════════════════════════════════════════════════
# Weight resolvers  ("who gets a say")
# ════════════════════════════════════════════════════════════════


class WeightResolver(abc.ABC):
    """
    Computes effective per-member weights from member **names** and base weights.

    ``label_ids`` (the GO id of each column, when the ensemble knows them) lets a
    resolver return labelwise weights.

    Returns:
            - ``[M]``       – scalar per-member weights
            - ``[M, B, 1]``  – per-member, per-protein weights (protein-level gating)
            - ``[M, L]``     – per-member, per-label weights (labelwise gating)
            - ``[M, B, L]``  – per-member, per-protein, per-label weights
    """

    @abc.abstractmethod
    def resolve(
        self,
        member_names: List[str],
        base_weights: List[float],
        member_scores: List[torch.Tensor],
        label_ids: Optional[Sequence[str]] = None,
    ) -> torch.Tensor: ...


class DefaultWeightResolver(WeightResolver):
    """
    Pass-through resolver: returns base weights (optionally normalized).

    This preserves the original behaviour when no resolver is specified.
    """

    def __init__(self, normalize: bool = False):
        self.normalize = normalize

    def resolve(self, member_names, base_weights, member_scores, label_ids=None):
        device = member_scores[0].device if member_scores else torch.device("cpu")
        w = torch.tensor(base_weights, dtype=torch.float32, device=device)
        if self.normalize:
            s = w.sum()
            if s > 0:
                w = w / s
        return w


class AlphaWeightResolver(WeightResolver):
    """
    Name-based alpha weighting for neural and sequence-search members.

    Scalar weights: ``alpha_map = {"diamond": 0.6, "cnn": 0.4}`` → ``[M]``.

    Per-aspect weights::

        alpha_map = {"diamond": {"MFO": 0.55, "BPO": 0.59, "CCO": 0.46},
                     "cnn":     {"MFO": 0.45, "BPO": 0.41, "CCO": 0.54}}

    give each label the weight of its own GO aspect (``[M, L]``), so one pass over
    all aspects scores every term as a per-aspect run would (DeepGOPlus weights each
    term by its namespace's alpha). A label's aspect comes from ``label_aspects``
    (GO id -> aspect) or ``go_obo``; labels whose aspect is unknown, or calls without
    label ids, use ``default_aspect`` (e.g. the run's ``dataset.aspect``).

    Members not in the map fall back to their base weight, as do labels with no
    aspect weight at all.
    """

    def __init__(
        self,
        alpha_map: Dict[str, Union[float, Dict[str, float]]],
        *,
        go_obo: Optional[Union[str, Path]] = None,
        label_aspects: Optional[Dict[str, str]] = None,
        default_aspect: Optional[str] = None,
    ):
        if not alpha_map:
            raise ValueError("alpha_map must be a non-empty dict.")
        self.alpha_map = {
            name: ({a: float(w) for a, w in spec.items()} if isinstance(spec, Mapping) else float(spec))
            for name, spec in alpha_map.items()
        }
        self.per_aspect = any(isinstance(spec, dict) for spec in self.alpha_map.values())
        self.go_obo = go_obo
        self.default_aspect = default_aspect
        self._label_aspects: Dict[str, Optional[str]] = dict(label_aspects or {})
        self._ontology = None
        if go_obo is not None:
            from profuse.data.goontology import GOOntology

            self._ontology = GOOntology().load(go_obo)
        self._warned_unknown = False

    def _aspect(self, go_id: str) -> Optional[str]:
        if go_id not in self._label_aspects:
            self._label_aspects[go_id] = (
                self._ontology.aspect_of(go_id) if self._ontology is not None else None
            )
        aspect = self._label_aspects[go_id]
        if aspect is None:
            if self.default_aspect is None and not self._warned_unknown:
                logger.warning(
                    "AlphaWeightResolver: no aspect for %s (and no default_aspect); "
                    "using member base weights for such labels.", go_id,
                )
                self._warned_unknown = True
            return self.default_aspect
        return aspect

    @staticmethod
    def _weight(spec, aspect: Optional[str], base_weight: float) -> float:
        if not isinstance(spec, dict):
            return spec
        return spec.get(aspect, base_weight) if aspect is not None else base_weight

    def resolve(self, member_names, base_weights, member_scores, label_ids=None):
        device = member_scores[0].device if member_scores else torch.device("cpu")
        specs = [self.alpha_map.get(n, bw) for n, bw in zip(member_names, base_weights)]
        if not self.per_aspect or label_ids is None:
            w = [self._weight(spec, self.default_aspect, bw) for spec, bw in zip(specs, base_weights)]
            return torch.tensor(w, dtype=torch.float32, device=device)
        aspects = [self._aspect(go_id) for go_id in label_ids]
        w = [[self._weight(spec, a, bw) for a in aspects] for spec, bw in zip(specs, base_weights)]
        return torch.tensor(w, dtype=torch.float32, device=device).view(len(specs), len(aspects))


class PrimaryFallbackWeightResolver(WeightResolver):
    """
    Protein-level gating: if the primary member is present, silence others.

    When the primary has any score > presence_eps for a protein, its predictions
    are trusted for that protein and all secondary members are zero-weighted.
    Otherwise, fall back to secondary members.
    """

    def __init__(self, primary_name: str, presence_eps: float = 0.01):
        self.primary_name = primary_name
        self.presence_eps = presence_eps

    def resolve(self, member_names, base_weights, member_scores, label_ids=None):
        if self.primary_name not in member_names:
            raise ValueError(
                f"PrimaryFallbackWeightResolver: primary '{self.primary_name}' not in members {member_names}"
            )
        device = member_scores[0].device
        M = len(member_names)
        B = member_scores[0].shape[0]

        primary_idx = member_names.index(self.primary_name)
        primary_max = member_scores[primary_idx].max(dim=1).values
        primary_active = primary_max > self.presence_eps

        w = (
            torch.tensor(base_weights, dtype=torch.float32, device=device)
            .view(M, 1, 1)
            .expand(-1, B, 1)
            .clone()
        )
        secondary = torch.ones(M, dtype=torch.bool, device=device)
        secondary[primary_idx] = False
        # Outer product (member x protein). Indexing w[list, bool_mask] would pair the
        # two index sets element-wise instead.
        silence = secondary.view(M, 1, 1) & primary_active.view(1, B, 1)
        return w.masked_fill(silence, 0.0)


class IdentityVetoWeightResolver(WeightResolver):
    """
    Advanced Name-Based Gating.

    Logic:
    If any member in 'veto_members' has a score > 'presence_eps' for a protein,
    all members NOT in 'veto_members' (the 'standard' members) are silenced (weight=0).
    """

    def __init__(
        self,
        veto_members: List[str],
        presence_eps: float = 0.01,
    ):
        self.veto_members = set(veto_members)
        self.presence_eps = presence_eps

    def resolve(
        self,
        member_names: List[str],
        base_weights: List[float],
        member_scores: List[torch.Tensor],
        label_ids: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        device = member_scores[0].device
        M = len(member_names)
        B = member_scores[0].shape[0]
        
        # 1. Map names to indices
        veto_indices = [i for i, name in enumerate(member_names) if name in self.veto_members]
        standard = torch.tensor(
            [name not in self.veto_members for name in member_names], dtype=torch.bool, device=device
        )

        # 2. Compute the Veto Signal (Protein-level)
        # Check if ANY veto member has a max score > eps for each protein in batch
        veto_active = torch.zeros(B, dtype=torch.bool, device=device)
        for idx in veto_indices:
            # [B, L] -> [B]
            member_max = member_scores[idx].max(dim=1).values
            veto_active |= (member_max > self.presence_eps)

        # 3. Build [M, B, 1] weight tensor
        # Start with base weights broadcasted
        w = torch.tensor(base_weights, dtype=torch.float32, device=device).view(M, 1, 1).expand(-1, B, 1).clone()

        # 4. Apply Veto: standard members are silenced for every vetoed protein
        # (outer product; w[list, bool_mask] would pair the index sets element-wise).
        silence = standard.view(M, 1, 1) & veto_active.view(1, B, 1)
        return w.masked_fill(silence, 0.0)  # Returns [M, B, 1] for the Combiner to use


# ════════════════════════════════════════════════════════════════
# Combiners
# ════════════════════════════════════════════════════════════════


class EnsembleCombiner(abc.ABC, nn.Module):
    @abc.abstractmethod
    def forward(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
        *,
        member_names: Optional[List[str]] = None,
        label_ids: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

class _BaseWeightedCombiner(EnsembleCombiner):
    """
    Stacks member scores into ``[M, B, L]``, resolves weights, applies
    ignore-missing masking, then delegates to ``_combine``.
    """

    def __init__(
        self,
        normalize_weights: bool = True,
        ignore_missing: bool = False,
        presence_eps: float = 0.0,
        weight_resolver: Optional[WeightResolver] = None,
    ):
        super().__init__()
        self.normalize_weights = normalize_weights
        self.ignore_missing = ignore_missing
        self.presence_eps = presence_eps
        self.weight_resolver = weight_resolver

    def _stack_and_resolve(
        self,
        member_scores: List[torch.Tensor],
        member_weights: List[float],
        member_names: Optional[List[str]] = None,
        label_ids: Optional[Sequence[str]] = None,
    ):
        """Stack to ``[M, B, L]`` and resolve base weights."""
        if not member_scores:
            raise ValueError(f"{type(self).__name__}: no member_scores provided.")
        device = member_scores[0].device
        stacked = torch.stack([s.to(device) for s in member_scores], dim=0)  # [M,B,L]
        M = stacked.shape[0]
        if len(member_weights) != M:
            raise ValueError(f"Expected {M} weights, got {len(member_weights)}.")

        if self.weight_resolver is not None and member_names:
            extra = {"label_ids": label_ids} if _accepts_label_ids(self.weight_resolver.resolve) else {}
            base_w = self.weight_resolver.resolve(member_names, member_weights, member_scores, **extra)
        else:
            base_w = torch.tensor(member_weights, dtype=torch.float32, device=device)
            if self.normalize_weights and (s := base_w.sum()) > 0:
                base_w = base_w / s
        return stacked, base_w

    def _effective_weights(self, stacked: torch.Tensor, base_w: torch.Tensor):
        """
        Turn base weights into effective per-(m,b,l) weights [M,B,L],
        applying ignore_missing / presence_eps if enabled.

        base_w may be:
          - [M]      -> broadcast to [M,1,1]
          - [M,B,1]  -> already per-protein (from PrimaryFallbackWeightResolver)
          - [M,L]    -> labelwise (broadcast across batch)
          - [M,B,L]  -> already per-protein, per-label
        """
        M, B, L = stacked.shape
        if base_w.dim() == 1:
            w = base_w.view(M, 1, 1)
        elif base_w.dim() == 2:
            if base_w.shape != (M, L):
                raise ValueError(
                    f"Expected base_w shape ({M}, {L}) for labelwise weights, got {tuple(base_w.shape)}"
                )
            w = base_w.view(M, 1, L)
        elif base_w.dim() == 3:
            if base_w.shape not in {(M, B, 1), (M, B, L), (M, 1, L)}:
                raise ValueError(
                    f"Expected base_w shape ({M}, {B}, 1), ({M}, {B}, {L}) or ({M}, 1, {L}); got {tuple(base_w.shape)}"
                )
            w = base_w
        else:
            raise ValueError(f"base_w must have 1, 2 or 3 dims; got {base_w.dim()} dims")

        if w.dim() == 3 and w.shape == (M, 1, L):
            w = w.expand(M, B, L)
        elif w.dim() == 3 and w.shape == (M, B, 1):
            w = w.expand(M, B, L)
        if not self.ignore_missing or self.presence_eps <= 0.0:
            return w
        mask = (stacked.abs() > self.presence_eps).float()
        return w * mask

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

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None):
        stacked, base_w = self._stack_and_resolve(member_scores, member_weights, member_names, label_ids)
        return self._combine(stacked, self._effective_weights(stacked, base_w))

    def to_config(self):
        return {
            "normalize_weights": self.normalize_weights,
            "ignore_missing": self.ignore_missing,
            "presence_eps": self.presence_eps,
        }


# ── concrete combiners ────────────────────────────────────────


class WeightedSumCombiner(_BaseWeightedCombiner):
    """Weighted sum (``normalize_weights=False``) or weighted mean (``True``)."""

    def _combine(self, stacked, w_eff):
        combined = (stacked * w_eff).sum(dim=0)  # [B,L]
        if not self.normalize_weights:
            return combined
        denom = w_eff.sum(dim=0)
        safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        return torch.where(denom > 0, combined / safe, torch.zeros_like(combined))

    def to_config(self):
        return {**super().to_config(), "_target_": f"{__name__}.WeightedSumCombiner"}


class LogitMeanCombiner(_BaseWeightedCombiner):
    """
    Weighted mean in logit space — strong opinions dominate.

    Assumes member scores are probabilities in ``[0, 1]``.
    """

    def _combine(self, stacked, w_eff):
        eps = 1e-6
        p = stacked.clamp(eps, 1.0 - eps)
        logits = torch.log(p / (1.0 - p))
        num = (logits * w_eff).sum(dim=0)
        denom = w_eff.sum(dim=0)
        safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        mean = torch.where(denom > 0, num / safe, torch.zeros_like(num))
        probs = torch.sigmoid(mean)
        return torch.where(denom > 0, probs, torch.zeros_like(probs))

    def to_config(self):
        return {**super().to_config(), "_target_": f"{__name__}.LogitMeanCombiner"}


class NoisyORCombiner(_BaseWeightedCombiner):
    """
    Noisy-OR: ``p = 1 − ∏_m (1 − p_m)^{w_m}``.

    Defaults to ``normalize_weights=False`` because weights act as exponents.
    """

    def __init__(
        self,
        normalize_weights: bool = False,
        ignore_missing: bool = True,
        presence_eps: float = 0.0,
        temperature: float = 1.0,
        **kw,
    ):
        super().__init__(
            normalize_weights=normalize_weights,
            ignore_missing=ignore_missing,
            presence_eps=presence_eps,
            **kw,
        )
        self.temperature = float(temperature)

    def _combine(self, stacked, w_eff):
        eps = 1e-6
        p = stacked.clamp(eps, 1.0 - eps)
        if self.temperature != 1.0:
            p = torch.sigmoid(torch.log(p / (1.0 - p)) / self.temperature)
        return 1.0 - ((1.0 - p) ** w_eff).prod(dim=0)

    def to_config(self):
        return {**super().to_config(), "temperature": self.temperature,
                "_target_": f"{__name__}.NoisyORCombiner"}


class MaxCombiner(EnsembleCombiner):
    """Element-wise max over members (weights are ignored)."""

    def __init__(self, ignore_missing: bool = False, presence_eps: float = 0.0):
        super().__init__()
        self.ignore_missing = ignore_missing
        self.presence_eps = presence_eps

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None):
        if not member_scores:
            raise ValueError("MaxCombiner: no member_scores.")
        device = member_scores[0].device
        stacked = torch.stack([s.to(device) for s in member_scores], dim=0)
        if not self.ignore_missing or self.presence_eps <= 0.0:
            return stacked.max(dim=0).values
        mask = stacked.abs() > self.presence_eps
        sentinel = torch.full_like(stacked, -1e9)
        vals = torch.where(mask, stacked, sentinel).max(dim=0).values
        return torch.where(mask.any(dim=0), vals, torch.zeros_like(vals))

    def to_config(self):
        return {"_target_": f"{__name__}.MaxCombiner",
                "ignore_missing": self.ignore_missing, "presence_eps": self.presence_eps}


class PrimaryFirstCombiner(EnsembleCombiner):
    """
    Use the primary member when present; otherwise fall back to secondary members.

    Primary is member_scores[0]. Presence is evaluated per protein:
      if max(primary_scores[b, :]) > presence_eps → use primary for that protein.
      else → use combined secondary scores.
    """

    def __init__(
        self,
        primary_name: Optional[str] = None,
        presence_eps: float = 0.01,
        secondary_threshold: float = 0.1,
        secondary_mode: str = "max",
    ):
        super().__init__()
        self.primary_name = primary_name
        self.presence_eps = presence_eps
        self.secondary_threshold = secondary_threshold
        allowed = {"max", "mean"}
        if secondary_mode not in allowed:
            raise ValueError(
                f"Invalid secondary_mode '{secondary_mode}'. Allowed values are {sorted(allowed)}."
            )
        self.secondary_mode = secondary_mode

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None):
        if not member_scores:
            raise ValueError("PrimaryFirstCombiner: no member_scores.")
        
        # Identify primary index
        primary_idx = 0
        if self.primary_name is not None and member_names is not None:
            if self.primary_name in member_names:
                primary_idx = member_names.index(self.primary_name)
            else:
                logger.warning(
                    "PrimaryFirstCombiner: primary_name '%s' not found in %s. Falling back to index 0.",
                    self.primary_name, member_names
                )

        primary = member_scores[primary_idx]
        if len(member_scores) == 1:
            return primary

        primary_present = primary.max(dim=1).values > self.presence_eps

        # Identify secondaries
        secondary_scores = [
            s for i, s in enumerate(member_scores) if i != primary_idx
        ]
        stacked_secondary = torch.stack(secondary_scores, dim=0)
        if self.secondary_threshold > 0:
            stacked_secondary = torch.where(
                stacked_secondary >= self.secondary_threshold,
                stacked_secondary,
                torch.zeros_like(stacked_secondary),
            )

        if self.secondary_mode == "max":
            secondary = stacked_secondary.max(dim=0).values
        else:
            secondary = stacked_secondary.mean(dim=0)

        combined = primary.clone()
        if (~primary_present).any():
            combined[~primary_present] = secondary[~primary_present]
        return combined

    def to_config(self):
        return {
            "_target_": f"{__name__}.PrimaryFirstCombiner",
            "primary_name": self.primary_name,
            "presence_eps": self.presence_eps,
            "secondary_threshold": self.secondary_threshold,
            "secondary_mode": self.secondary_mode,
        }


class LabelwiseReliabilityLogitCombiner(_BaseWeightedCombiner):
    """
    Logit-mean weighted by a per-(member, label) reliability matrix ``[M, L]``.

    ``w_eff[m,b,l] = base_w[m] × reliability[m,l] × presence_mask[m,b,l]``
    """

    def __init__(
        self,
        reliability: Union[torch.Tensor, np.ndarray, List[List[float]]],
        *,
        normalize_weights: bool = True,
        ignore_missing: bool = False,
        presence_eps: float = 0.0,
    ):
        super().__init__(
            normalize_weights=normalize_weights,
            ignore_missing=ignore_missing,
            presence_eps=presence_eps,
        )
        r = reliability if isinstance(reliability, torch.Tensor) else torch.tensor(reliability)
        if r.dim() != 2:
            raise ValueError(f"reliability must be [M, L], got {tuple(r.shape)}")
        self._reliability = r.float()

    @property
    def reliability(self) -> torch.Tensor:
        return self._reliability

    def _combine(self, stacked, w_eff_base):
        M, B, L = stacked.shape
        r = self._reliability.to(stacked.device)
        if r.shape != (M, L):
            raise ValueError(f"reliability shape {tuple(r.shape)} != ({M}, {L})")
        w_eff = w_eff_base * r.view(M, 1, L)
        eps = 1e-6
        p = stacked.clamp(eps, 1.0 - eps)
        logits = torch.log(p / (1.0 - p))
        num = (logits * w_eff).sum(dim=0)
        denom = w_eff.sum(dim=0)
        safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        mean = torch.where(denom > 0, num / safe, torch.zeros_like(num))
        probs = torch.sigmoid(mean)
        return torch.where(denom > 0, probs, torch.zeros_like(probs))

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None):
        stacked, base_w = self._stack_and_resolve(member_scores, member_weights, member_names, label_ids)
        w_eff_base = self._effective_weights(stacked, base_w)
        return self._combine(stacked, w_eff_base)

    def to_config(self):
        return {**super().to_config(),
                "_target_": f"{__name__}.LabelwiseReliabilityLogitCombiner"}


class MetaLearnerCombiner(EnsembleCombiner):
    """Concatenates member scores and delegates to a scikit-learn meta-estimator."""

    def __init__(self, meta_estimator: Any = None, meta_estimator_path: Optional[str] = None):
        super().__init__()
        if meta_estimator is None and meta_estimator_path is not None:
            import joblib
            self.meta_estimator = joblib.load(meta_estimator_path)
        else:
            self.meta_estimator = meta_estimator

    @staticmethod
    def _feature_tensor(member_scores: List[torch.Tensor]) -> torch.Tensor:
        if not member_scores:
            raise ValueError("MetaLearnerCombiner: no member_scores.")
        expected = member_scores[0].shape
        for i, scores in enumerate(member_scores):
            if scores.shape != expected:
                raise ValueError(
                    f"MetaLearnerCombiner: member_scores[{i}] shape {tuple(scores.shape)} "
                    f"!= {tuple(expected)}."
                )
        return torch.cat(member_scores, dim=1)

    def fit(self, member_scores, labels):
        if self.meta_estimator is None:
            raise ValueError("MetaLearnerCombiner.fit requires a meta_estimator.")
        cat = self._feature_tensor(member_scores)
        y = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
        self.meta_estimator.fit(cat.detach().cpu().numpy(), y)
        return self

    @staticmethod
    def _positive_class_column(proba: np.ndarray, classes: Optional[np.ndarray]) -> np.ndarray:
        arr = np.asarray(proba)
        if arr.ndim == 1:
            return arr
        if arr.ndim != 2:
            raise ValueError(f"predict_proba output must be 1D or 2D per label, got {arr.shape}.")

        if classes is not None:
            classes = np.asarray(classes)
            pos = np.where(classes == 1)[0]
            if len(pos) > 0:
                return arr[:, int(pos[0])]
            return np.zeros(arr.shape[0], dtype=arr.dtype)

        if arr.shape[1] == 1:
            return arr[:, 0]
        return arr[:, -1]

    def _coerce_estimator_output(self, raw: Any, *, device: torch.device, num_labels: int) -> torch.Tensor:
        if isinstance(raw, list):
            classes = getattr(self.meta_estimator, "classes_", None)
            cols = []
            for i, proba in enumerate(raw):
                cls = classes[i] if classes is not None and i < len(classes) else None
                cols.append(self._positive_class_column(np.asarray(proba), cls))
            arr = np.stack(cols, axis=1)
        else:
            arr = np.asarray(raw)
            if arr.ndim == 3:
                if arr.shape[-1] == 1:
                    arr = arr[..., 0]
                else:
                    arr = arr[..., -1]
            elif arr.ndim == 2:
                if arr.shape[1] == num_labels:
                    pass
                elif num_labels == 1:
                    arr = self._positive_class_column(arr, None).reshape(-1, 1)
                else:
                    raise ValueError(
                        f"Estimator output shape {arr.shape} does not match {num_labels} labels."
                    )
            elif arr.ndim == 1 and num_labels == 1:
                arr = arr.reshape(-1, 1)
            else:
                raise ValueError(
                    f"Estimator output shape {arr.shape} does not match {num_labels} labels."
                )

        if arr.ndim != 2 or arr.shape[1] != num_labels:
            raise ValueError(
                f"Estimator output shape {arr.shape} does not match {num_labels} labels."
            )
        return torch.as_tensor(arr, dtype=torch.float32, device=device)

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None):
        if self.meta_estimator is None:
            raise ValueError("MetaLearnerCombiner.forward requires a meta_estimator.")
        cat = self._feature_tensor(member_scores)
        x = cat.detach().cpu().numpy()
        if hasattr(self.meta_estimator, "predict_proba"):
            raw = self.meta_estimator.predict_proba(x)
        elif hasattr(self.meta_estimator, "predict"):
            raw = self.meta_estimator.predict(x)
        else:
            raise ValueError("meta_estimator must implement predict_proba or predict.")
        return self._coerce_estimator_output(raw, device=cat.device, num_labels=member_scores[0].shape[1])


# ════════════════════════════════════════════════════════════════
# Ensemble model
# ════════════════════════════════════════════════════════════════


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
        members: List[EnsembleMember],
        *,
        combiner: EnsembleCombiner,
        label_space: Optional[LabelSpacePolicy] = None,
        apply_sigmoid: bool = False,
        diversity_bonuses: Optional[List[float]] = None,
        confidence_thresholds: Optional[List[float]] = None,
        noise_std: Optional[List[float]] = None,
    ):
        super().__init__()
        if not members:
            raise ValueError("EnsembleModel requires at least one member.")
        self.label_space = label_space or BatchLocalLabelSpace()
        self.members = nn.ModuleList(members)
        self.combiner = combiner
        self.apply_sigmoid = apply_sigmoid
        self.diversity_bonuses = self._bcast(diversity_bonuses, 0.0)
        self.conf_thresholds = self._bcast(confidence_thresholds, 0.0)
        self.noise_std = self._bcast(noise_std, 0.0)

        # Log per-member feature_key expectations for debugging
        for m in self.members:
            fk = getattr(m, 'expected_feature_key', None)
            if fk is not None:
                logger.info(
                    "Ensemble member '%s' expects feature_key='%s'",
                    m.name, fk,
                )

    # --------------------------------------------------------
    # Helper: broadcast member-specific scalars
    # --------------------------------------------------------
    def _bcast(self, val, default: float):
        n = len(self.members)
        if val is None:
            return [default] * n
        if isinstance(val, (float, int)):
            return [float(val)] * n
        if len(val) != n:
            raise ValueError(f"Expected {n} values, got {len(val)}")
        return [float(v) for v in val]

    @property
    def member_weights(self) -> List[float]:
        return [m.weight + d for m, d in zip(self.members, self.diversity_bonuses)]

    def _device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _apply_effects(self, scores: torch.Tensor, idx: int):
        std = self.noise_std[idx]
        if std > 0:
            scores = scores + torch.randn_like(scores) * std
        thr = self.conf_thresholds[idx]
        if thr > 0:
            scores = torch.where(scores >= thr, scores, 0.0)
        return scores

    # ── core pipeline ──────────────────────────────────────────

    def _collect_member_scores(self, protein_input, go_input) -> List[torch.Tensor]:
        device = self._device()
        batch_ids = list(protein_input.protein_ids)

        per_member, flat = [], []
        for member in self.members:
            t = member.predict_triples(protein_input, go_input=go_input)
            per_member.append(t)
            flat.extend(t)

        self.label_space.build_label_space(flat)
        return [
            self._apply_effects(
                self.label_space.map_triples_to_tensor(triples, batch_ids, device), i
            )
            for i, triples in enumerate(per_member)
        ]

    def forward(self, protein_input, go_input=None):
        scores = self._collect_member_scores(protein_input, go_input)
        names = [m.name for m in self.members]
        extra = (
            {"label_ids": list(self.label_space.idx_to_go)}
            if _accepts_label_ids(self.combiner.forward) else {}
        )
        combined = self.combiner(scores, self.member_weights, member_names=names, **extra)
        if self.apply_sigmoid:
            combined = torch.sigmoid(combined)
        return combined

    def predict(self, protein_input, go_input=None, min_score=0.0, topk=None):
        combined = self.forward(protein_input, go_input)
        return self.label_space.tensor_to_triples(
            combined, list(protein_input.protein_ids), min_score=min_score, topk=topk,
        )

    def predict_loader(self, dataloader, *, go_input=None, device=None):
        device = device or self._device()
        self.eval().to(device)
        all_triples: List[MemberPrediction] = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Ensemble prediction"):
                if hasattr(batch, "to"):
                    batch = batch.to(device)
                all_triples.extend(self.predict(batch, go_input=go_input))
        return all_triples

    def collect_scores_(self, dataloader, *, go_input=None, device=None):
        """Collect per-member ``[N, L]`` score tensors and labels across all batches."""
        if not isinstance(self.label_space, GlobalFixedLabelSpace):
            # Batch-local / dynamic spaces give each batch its own columns, so the
            # concatenated scores would not line up with each other or with batch.labels.
            raise ValueError(
                "collect_scores_ requires a GlobalFixedLabelSpace whose label order matches "
                f"batch.labels; got {type(self.label_space).__name__}."
            )
        device = device or self._device()
        self.eval().to(device)
        n = len(self.members)
        buckets = [[] for _ in range(n)]
        all_labels = []
        with torch.no_grad():
            for batch in dataloader:
                if hasattr(batch, "to"):
                    batch = batch.to(device)
                for i, s in enumerate(self._collect_member_scores(batch, go_input)):
                    buckets[i].append(s.cpu())
                labels = getattr(batch, "labels", None)
                if labels is None:
                    raise ValueError("batch.labels required for meta-learning.")
                all_labels.append(labels if isinstance(labels, torch.Tensor) else torch.as_tensor(labels))
        return (
            [torch.cat(b, dim=0) for b in buckets],
            torch.cat([l.cpu() for l in all_labels], dim=0),
        )

    # ── serialisation ──────────────────────────────────────────

    @classmethod
    def from_config(cls, cfg: dict):
        ls_cfg = cfg.get("label_space")
        label_space = cls._instantiate(ls_cfg) if ls_cfg else None
        combiner = cls._instantiate(cfg["combiner"])
        members = [cls._instantiate(m) for m in cfg.get("members", [])]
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
    def _instantiate(cfg: dict):
        target = cfg.get("_target_")
        if not target:
            raise ValueError("Config missing _target_: " + str(cfg))
        mod, cls_name = target.rsplit(".", 1)
        klass = getattr(__import__(mod, fromlist=[cls_name]), cls_name)
        kwargs = {k: v for k, v in cfg.items() if k != "_target_"}
        return klass.from_config(kwargs) if hasattr(klass, "from_config") else klass(**kwargs)

    def to_config(self) -> dict:
        _cfg = lambda o: o.to_config() if hasattr(o, "to_config") else None
        return {
            "_target_": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "apply_sigmoid": self.apply_sigmoid,
            "diversity_bonuses": self.diversity_bonuses,
            "confidence_thresholds": self.conf_thresholds,
            "noise_std": self.noise_std,
            "label_space": _cfg(self.label_space),
            "combiner": _cfg(self.combiner),
            "members": [_cfg(m) for m in self.members],
        }
