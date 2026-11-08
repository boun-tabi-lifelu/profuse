"""
Ensemble prediction system for combining multiple protein function annotation models.

Architecture
============
The system has four layers, each with a single responsibility:

1. **Members** produce raw (protein_id, go_term_id, score) triples.
   ``EnsembleMember`` → ``NeuralEnsembleMember``, ``BaselineEnsembleMember``,
   ``FilePredictionEnsembleMember``.

2. **Label-space policies** align heterogeneous triples into dense [B, L] tensors.
   ``LabelSpacePolicy`` → ``BatchLocalLabelSpace`` (default), ``GlobalFixedLabelSpace``.

3. **Weight resolvers** decide *who gets a say*: effective per-member weights
   computed from member **names** and base weights.
   ``WeightResolver`` → ``AlphaWeightResolver``, ``PrimaryFallbackWeightResolver``.

4. **Combiners** perform the aggregation (*how they are merged*).
   ``EnsembleCombiner`` → ``WeightedSumCombiner``, ``MetaLearnerCombiner``.

Scenario Quick-Reference
========================
+-----------------+---------------------+------------------------------------------+-----------------------+
| Scenario        | Combiner            | Weight resolver                          | Config                |
+=================+=====================+==========================================+=======================+
| Mean / seeds    | WeightedSumCombiner | —                                        | weighted_sum.yaml     |
| DeepGOPlus      | WeightedSumCombiner | AlphaWeightResolver({"diamond": α,       | deepgoplus.yaml       |
|                 | (normalize=False)   |                      "cnn": 1 − α})      |                       |
| Homology-first  | WeightedSumCombiner | PrimaryFallbackWeightResolver("diamond") | primary_fallback.yaml |
| Stacking        | MetaLearnerCombiner | —                                        | meta_rf.yaml          |
+-----------------+---------------------+------------------------------------------+-----------------------+

A score a member did not produce is 0 and counts as such, so DeepGOPlus's
``α·diamond + (1 − α)·cnn`` treats a missing DIAMOND score as 0. On CAFA3 predictions,
noisy-OR, max and logit-mean combiners never beat the weighted mean, and treating low
or absent scores as "missing" (renormalising weights per label) cost 0.03-0.04 Fmax when
a sparse member (DIAMOND) was mixed with a dense one (a CNN), so neither is offered.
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


def _accepts_kwarg(fn, name: str) -> bool:
    """True if ``fn`` takes keyword ``name`` (or ``**kwargs``). Resolvers/combiners written
    before a keyword was added keep their original signature."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is p.VAR_KEYWORD for p in params)


def _accepts_label_ids(fn) -> bool:
    """True if ``fn`` takes a ``label_ids`` keyword."""
    return _accepts_kwarg(fn, "label_ids")

"""
Label space policies
====================

- BatchLocalLabelSpace (default):
    - The label space is the union of GO terms the members predict for the batch.
    - Right for prediction: each batch is decoded back to triples before the next.
    - Columns differ between batches, so scores across batches are NOT aligned.

- GlobalFixedLabelSpace:
    - A predefined label order (e.g. a dataset's go_terms_to_ids).
    - Labels outside it are dropped (unknown_label_policy: "drop"/"warn"/"error").
    - Required by MetaLearnerCombiner and collect_scores_, which need one label order
      that matches batch.labels.

In both, a label a member did not predict for a protein has score 0.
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
                        "Use BatchLocalLabelSpace (the default) or include it in the fixed label_map."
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


class BatchLocalLabelSpace(_BaseLabelSpaceCore):
    """
    Label space that is rebuilt *per batch* (the EnsembleModel default).

    Behavior:
      - build_label_space(triples) resets label_map and idx_to_go.
      - The label space is the union of GO terms appearing in 'triples' for
        the current batch only, so members with different output spaces are
        combined over the union of their labels.
      - No label information is carried across batches.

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
    Protein-level gating: trust the primary member(s) where they have predictions.

    For each protein where any primary member has a score > ``presence_eps``, all
    other members are zero-weighted; elsewhere every member keeps its base weight.
    ``primary_name`` is one member name or a list of names. Returns ``[M, B, 1]``.
    """

    def __init__(self, primary_name: Union[str, Sequence[str]], presence_eps: float = 0.01):
        self.primary_name = primary_name
        self.primary_names = [primary_name] if isinstance(primary_name, str) else list(primary_name)
        self.presence_eps = presence_eps

    def resolve(self, member_names, base_weights, member_scores, label_ids=None):
        missing = [n for n in self.primary_names if n not in member_names]
        if missing:
            raise ValueError(
                f"PrimaryFallbackWeightResolver: primary '{missing[0]}' not in members {member_names}"
            )
        device = member_scores[0].device
        M = len(member_names)
        B = member_scores[0].shape[0]

        primary = torch.tensor([n in self.primary_names for n in member_names], dtype=torch.bool, device=device)
        primary_active = torch.zeros(B, dtype=torch.bool, device=device)
        for i in primary.nonzero().flatten().tolist():
            if member_scores[i].shape[1] > 0:
                primary_active |= member_scores[i].max(dim=1).values > self.presence_eps

        w = (
            torch.tensor(base_weights, dtype=torch.float32, device=device)
            .view(M, 1, 1)
            .expand(-1, B, 1)
            .clone()
        )
        # Outer product (member x protein). Indexing w[list, bool_mask] would pair the
        # two index sets element-wise instead.
        silence = ~primary.view(M, 1, 1) & primary_active.view(1, B, 1)
        return w.masked_fill(silence, 0.0)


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


class WeightedSumCombiner(EnsembleCombiner):
    """
    Weighted sum of member scores (``normalize_weights=False``) or weighted mean
    (``True``: divided by the sum of the weights, per protein and label).

    Weights are the members' base weights, or come from ``weight_resolver`` as
    ``[M]``, ``[M, L]``, ``[M, B, 1]``, ``[M, 1, L]`` or ``[M, B, L]``. A score a
    member did not produce is 0 and still counts in the mean.
    """

    def __init__(
        self,
        normalize_weights: bool = True,
        weight_resolver: Optional[WeightResolver] = None,
    ):
        super().__init__()
        self.normalize_weights = normalize_weights
        self.weight_resolver = weight_resolver

    def _weights(self, member_scores, member_weights, member_names, label_ids) -> torch.Tensor:
        if self.weight_resolver is not None and member_names:
            extra = {"label_ids": label_ids} if _accepts_label_ids(self.weight_resolver.resolve) else {}
            return self.weight_resolver.resolve(member_names, member_weights, member_scores, **extra)
        return torch.tensor(member_weights, dtype=torch.float32, device=member_scores[0].device)

    @staticmethod
    def _broadcast(w: torch.Tensor, M: int, B: int, L: int) -> torch.Tensor:
        """Expand resolver weights to ``[M, B, L]``."""
        if w.dim() == 1:
            w = w.view(M, 1, 1)
        elif w.dim() == 2:
            if w.shape != (M, L):
                raise ValueError(
                    f"Expected base_w shape ({M}, {L}) for labelwise weights, got {tuple(w.shape)}"
                )
            w = w.view(M, 1, L)
        elif w.dim() == 3:
            if w.shape not in {(M, B, 1), (M, B, L), (M, 1, L)}:
                raise ValueError(
                    f"Expected base_w shape ({M}, {B}, 1), ({M}, {B}, {L}) or ({M}, 1, {L}); got {tuple(w.shape)}"
                )
        else:
            raise ValueError(f"base_w must have 1, 2 or 3 dims; got {w.dim()} dims")
        return w.expand(M, B, L)

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None):
        if not member_scores:
            raise ValueError("WeightedSumCombiner: no member_scores provided.")
        device = member_scores[0].device
        stacked = torch.stack([s.to(device) for s in member_scores], dim=0)  # [M, B, L]
        M, B, L = stacked.shape
        if len(member_weights) != M:
            raise ValueError(f"Expected {M} weights, got {len(member_weights)}.")
        w = self._broadcast(
            self._weights(member_scores, member_weights, member_names, label_ids).to(device), M, B, L
        )
        combined = (stacked * w).sum(dim=0)  # [B, L]
        if not self.normalize_weights:
            return combined
        denom = w.sum(dim=0)
        safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        return torch.where(denom > 0, combined / safe, torch.zeros_like(combined))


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


class LabelDiffusionCombiner(EnsembleCombiner):
    """
    SPROF-GO combination (Yuan et al., Brief. Bioinform. 2023): homology label diffusion
    (S2F, Torres et al. 2021) with the members' scores as the prior.

    The prior is ``prior_combiner`` applied to the member scores (default: the weighted
    mean, i.e. a single member's own scores). The prior of the batch's proteins is then
    diffused over a homology graph of those proteins and the reference proteins they hit,
    ``F = (I + lamda * L)^-1 [Y_seeds; prior]`` (``LabelDiffusionBaseline.diffuse_scores``),
    in the ensemble's label space; seed labels outside it are dropped. SPROF-GO diffuses
    in the model's label space, so pair this combiner with a ``GlobalFixedLabelSpace`` over
    the member's label map.

    ``diffusion`` is a ``LabelDiffusionBaseline`` (or its config) whose aligner's ``work_dir``
    holds the reference (``train_records.pkl`` and the aligner's database, e.g. from
    ``profuse.baseline mode=train_eval baseline=label_diffusion`` on train + val proteins); the
    aligner runs both the seed and the graph search. Its ``prior_predictions`` is not used. The diffusion is transductive over each ensemble
    batch: SPROF-GO diffuses up to 5,000 queries at once, so run inference with a batch
    size of that order. Proteins without a sequence keep their prior.
    """

    def __init__(
        self,
        diffusion: Any,
        prior_combiner: Optional[EnsembleCombiner] = None,
        num_threads: int = 0,
    ):
        super().__init__()
        if isinstance(diffusion, (DictConfig, dict)):
            diffusion = instantiate(diffusion)
        if not hasattr(diffusion, "diffuse_scores"):
            raise TypeError(f"diffusion must provide diffuse_scores(); got {type(diffusion).__name__}.")
        self.diffusion = diffusion
        self.prior_combiner = prior_combiner if prior_combiner is not None else WeightedSumCombiner(
            normalize_weights=True
        )
        self.num_threads = int(num_threads)

    def forward(
        self,
        member_scores,
        member_weights,
        *,
        member_names=None,
        label_ids=None,
        protein_ids=None,
        sequences=None,
    ):
        if label_ids is None or protein_ids is None:
            raise ValueError("LabelDiffusionCombiner needs label_ids and protein_ids (use it inside EnsembleModel).")
        extra = {"label_ids": label_ids} if _accepts_label_ids(self.prior_combiner.forward) else {}
        prior = self.prior_combiner(member_scores, member_weights, member_names=member_names, **extra)
        if sequences is None:
            sequences = [None] * len(protein_ids)
        if len(sequences) != len(protein_ids) or prior.shape != (len(protein_ids), len(label_ids)):
            raise ValueError(
                f"LabelDiffusionCombiner: {len(protein_ids)} proteins, {len(sequences)} sequences, "
                f"{len(label_ids)} labels, prior {tuple(prior.shape)}."
            )
        keep = [i for i, seq in enumerate(sequences) if seq]
        out = prior.detach().clone()
        if keep:
            items = [(str(protein_ids[i]), ProteinRecord(uid=str(protein_ids[i]), sequence=sequences[i])) for i in keep]
            label2id = {str(go): j for j, go in enumerate(label_ids)}
            diffused = self.diffusion.diffuse_scores(
                items, prior[keep].detach().cpu().numpy(), label2id, num_threads=self.num_threads,
            )
            out[keep] = torch.as_tensor(diffused, dtype=out.dtype, device=out.device)
        return out


# ════════════════════════════════════════════════════════════════
# Ensemble model
# ════════════════════════════════════════════════════════════════


class EnsembleModel(nn.Module):
    """
    Ensemble model that:

    - Collects triples from each ensemble member
    - Uses a LabelSpacePolicy to map triples → [B, L] tensors
    - Combines scores (WeightedSum, MetaLearner)
    - Optionally converts back to triples
    """

    def __init__(
        self,
        members: List[EnsembleMember],
        *,
        combiner: EnsembleCombiner,
        label_space: Optional[LabelSpacePolicy] = None,
        apply_sigmoid: bool = False,
    ):
        super().__init__()
        if not members:
            raise ValueError("EnsembleModel requires at least one member.")
        self.label_space = label_space or BatchLocalLabelSpace()
        self.members = nn.ModuleList(members)
        self.combiner = combiner
        self.apply_sigmoid = apply_sigmoid

        # Log per-member feature_key expectations for debugging
        for m in self.members:
            fk = getattr(m, 'expected_feature_key', None)
            if fk is not None:
                logger.info(
                    "Ensemble member '%s' expects feature_key='%s'",
                    m.name, fk,
                )

    @property
    def member_weights(self) -> List[float]:
        return [m.weight for m in self.members]

    def _device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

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
            self.label_space.map_triples_to_tensor(triples, batch_ids, device)
            for triples in per_member
        ]

    def forward(self, protein_input, go_input=None):
        scores = self._collect_member_scores(protein_input, go_input)
        names = [m.name for m in self.members]
        extra = {}
        if _accepts_label_ids(self.combiner.forward):
            extra["label_ids"] = list(self.label_space.idx_to_go)
        # Combiners that need the batch's proteins (e.g. LabelDiffusionCombiner, which builds a
        # homology graph over them) declare protein_ids / sequences keywords.
        if _accepts_kwarg(self.combiner.forward, "protein_ids"):
            extra["protein_ids"] = list(protein_input.protein_ids)
        if _accepts_kwarg(self.combiner.forward, "sequences"):
            extra["sequences"] = getattr(protein_input, "sequences", None)
        combined = self.combiner(scores, self.member_weights, member_names=names, **extra)
        if self.apply_sigmoid:
            combined = torch.sigmoid(combined)
        return combined

    def predict(self, protein_input, go_input=None, min_score: Optional[float] = None, topk=None):
        """
        Combined scores as triples. With ``min_score=None`` every positive score is
        kept; a 0 is a label no member scored for that protein (label-space padding),
        which is never a prediction.
        """
        combined = self.forward(protein_input, go_input)
        if min_score is None:
            min_score = torch.finfo(combined.dtype).tiny
        return self.label_space.tensor_to_triples(
            combined, list(protein_input.protein_ids), min_score=min_score, topk=topk,
        )

    def predict_loader(self, dataloader, *, go_input=None, device=None, min_score: Optional[float] = None):
        device = device or self._device()
        self.eval().to(device)
        all_triples: List[MemberPrediction] = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Ensemble prediction"):
                if hasattr(batch, "to"):
                    batch = batch.to(device)
                all_triples.extend(self.predict(batch, go_input=go_input, min_score=min_score))
        return all_triples

    def collect_scores_(self, dataloader, *, go_input=None, device=None):
        """Collect per-member ``[N, L]`` score tensors and labels across all batches."""
        if not isinstance(self.label_space, GlobalFixedLabelSpace):
            # A batch-local space gives each batch its own columns, so the concatenated
            # scores would not line up with each other or with batch.labels.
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
