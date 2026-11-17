# profuse/data/splitting/splits.py
import copy
import dataclasses
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from abc import ABC, abstractmethod
from typing import (
    Optional,
    ClassVar,
    Dict,
    List,
    Literal,
    Set,
    Tuple,
    Any,
    Iterable,
)

import re

from collections import defaultdict

import pandas as pd
from sklearn.model_selection import train_test_split

from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.io.cafa import write_cafa5
from profuse.data.io.pdbch import write_pdbch
from profuse.data.sequence_utils import (
    cdhit_wrapper,
    filter_by_similarity,
    compute_mmseqs_max_similarity_to_train,
    mmseqs_cluster_wrapper,
)
from profuse.data.structural_utils import (
    build_uid_structure_symlink_dir,
    cluster_union_find,
    resolve_structure_file_path,
)
from profuse.models.baselines.foldseek import FoldseekBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline

logger = logging.getLogger(__name__)


# -----------------------------
# Split types
# -----------------------------
class SplitType(Enum):
    RANDOM = "random"
    TEMPORAL = "temporal"
    THREE_WAY_TEMPORAL = "three_way_temporal"
    SPECIES = "species"
    SEQUENCE_SIMILARITY = "sequence_similarity"
    STRUCTURAL_SIMILARITY = "structural_similarity"
    TEMPORAL_SIMILARITY_STRATIFIED = "temporal_similarity_stratified"
    SIMILARITY_STRATIFIED = "similarity_stratified"


# -----------------------------
# Context passed from runner/manager
# -----------------------------
@dataclass
class SplitContext:
    """
    Extra inputs for strategies that need more than one in-memory dataset.

    - dataset_t1: "new release" for TemporalSplit
    - dataset_t2: third release for ThreeWayTemporalSplit
    - similarity_dataset: reference dataset used to compute similarity against
      while the primary dataset is the one being subsetted
    - similarity_partitions: optional labels describing the reference dataset
      partitions, for example ("train", "val")
    - structures_dir: needed for Foldseek-based structural splits
    """
    dataset_t1: Optional[ProteinDataset] = None
    dataset_t2: Optional[ProteinDataset] = None
    similarity_dataset: Optional[ProteinDataset] = None
    similarity_partitions: Optional[Tuple[str, ...]] = None
    structures_dir: Optional[Path] = None


# -----------------------------
# Artifact output configuration
# -----------------------------
@dataclass
class SplitSaveOptions:
    output_path: Path
    protein_ids: bool = True
    annotations: bool = False
    sequences: bool = False
    annotation_format: Literal["json", "cafa5", "pdbch"] = "json"
    save_test_subset_manifest: bool = True
    test_subset_manifest_name: str = "test.csv"


# -----------------------------
# Split results
# -----------------------------
@dataclass
class SplitResult:
    train: ProteinDataset
    val: ProteinDataset
    test: ProteinDataset
    test_subsets: Dict[str, ProteinDataset]
    split_type: SplitType


def _normalize_similarity_thresholds(thresholds: Iterable[float | int]) -> List[float]:
    normalized: List[float] = []
    for raw_threshold in thresholds:
        threshold = float(raw_threshold)
        if threshold > 1.0:
            threshold /= 100.0
        if threshold <= 0.0 or threshold > 1.0:
            raise ValueError(
                f"Similarity threshold must be in (0, 1] or (0, 100], got {raw_threshold!r}"
            )
        normalized.append(threshold)

    if not normalized:
        raise ValueError("thresholds must be non-empty")

    return sorted(normalized)


def _threshold_percent_label(threshold: float) -> str:
    return str(int(round(float(threshold) * 100)))


def _format_similarity_thresholds(thresholds: Iterable[float | int]) -> str:
    return ",".join(f"lt_{_threshold_percent_label(float(threshold))}" for threshold in thresholds)


VALID_SPLIT_PARTITIONS = ("train", "val", "test")
DIFFICULTY_HARD_MAX = 0.30
DIFFICULTY_MEDIUM_MAX = 0.70
DIFFICULTY_LEVELS = ("hard", "medium", "easy")
DIFFICULTY_BUCKET_ORDER = {"hard": 0, "medium": 1, "easy": 2}
SEQ_DIFFICULTY_SUBSET_NAMES = tuple(f"seq_{level}" for level in DIFFICULTY_LEVELS)
STRUCT_DIFFICULTY_SUBSET_NAMES = tuple(f"struct_{level}" for level in DIFFICULTY_LEVELS)
TEMPORAL_NK_SEQ_REMOTE_MAX = 0.30
TEMPORAL_NK_SEQ_EASY_MIN = 0.70
TEMPORAL_NK_STRUCT_REMOTE_MIN = 0.50
TEMPORAL_NK_STRUCT_EASY_MIN = 0.80
TEMPORAL_NK_BUCKET_NAMES = ("LK", "NK_easy", "NK_remote", "NK_intermediate", "NK_hard")
SIMILARITY_BUCKET_NAMES = ("easy", "remote", "intermediate", "hard")
SIMILARITY_BUCKET_ORDER = {
    bucket: idx
    for idx, bucket in enumerate(SIMILARITY_BUCKET_NAMES)
}
TEST_SUBSET_REFERENCE_CHOICES = ("train", "train,val")


def _format_test_subset_sizes(
    thresholds: Iterable[float | int],
    test_subsets: Dict[str, ProteinDataset],
) -> str:
    parts: List[str] = []
    for threshold in thresholds:
        subset_name = f"lt_{_threshold_percent_label(float(threshold))}"
        subset_ds = test_subsets.get(subset_name)
        size = len(subset_ds.records) if subset_ds is not None else 0
        parts.append(f"{subset_name}={size}")
    return " ".join(parts)


def _format_named_subset_sizes(
    subset_names: Iterable[str],
    test_subsets: Dict[str, ProteinDataset],
) -> str:
    parts: List[str] = []
    for subset_name in subset_names:
        subset_ds = test_subsets.get(subset_name)
        size = len(subset_ds.records) if subset_ds is not None else 0
        parts.append(f"{subset_name}={size}")
    return " ".join(parts)


def _format_threshold_set_sizes(
    thresholds: Iterable[float | int],
    subsets_by_threshold: Dict[float, Set[str]],
) -> str:
    parts: List[str] = []
    for threshold in thresholds:
        size = len(subsets_by_threshold.get(float(threshold), set()))
        parts.append(f"lt_{_threshold_percent_label(float(threshold))}={size}")
    return " ".join(parts)


def _difficulty_bucket_for_similarity(score: float) -> str:
    if score < DIFFICULTY_HARD_MAX:
        return "hard"
    if score < DIFFICULTY_MEDIUM_MAX:
        return "medium"
    return "easy"


def _build_difficulty_bucket_members(
    max_similarity_to_train: Dict[str, float],
    *,
    prefix: str,
) -> Tuple[Dict[str, Set[str]], Dict[str, str]]:
    bucket_members: Dict[str, Set[str]] = {
        f"{prefix}_{level}": set()
        for level in DIFFICULTY_LEVELS
    }
    uid_to_bucket: Dict[str, str] = {}

    for uid, raw_score in max_similarity_to_train.items():
        bucket = _difficulty_bucket_for_similarity(float(raw_score))
        bucket_members[f"{prefix}_{bucket}"].add(uid)
        uid_to_bucket[uid] = bucket

    return bucket_members, uid_to_bucket


def _normalize_similarity_score(score: float) -> float:
    """
    Normalize similarity values onto a 0-1 scale.

    Sequence identity often arrives as percent identity (0-100), while
    structure-derived scores such as TM-score already live in [0, 1].
    """
    value = float(score)
    if value > 1.0:
        value /= 100.0
    return value


def _parse_partition_spec(
    partition_spec: Optional[str],
    *,
    role: str,
) -> List[str]:
    if partition_spec is None:
        return []

    raw_value = str(partition_spec).strip()
    if not raw_value:
        return []

    partitions: List[str] = []
    seen: Set[str] = set()
    for raw_part in raw_value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if part not in VALID_SPLIT_PARTITIONS:
            raise ValueError(
                f"Unknown {role} partition '{part}'. "
                f"Expected one of: {', '.join(VALID_SPLIT_PARTITIONS)}."
            )
        if part not in seen:
            partitions.append(part)
            seen.add(part)

    if not partitions:
        raise ValueError(f"No valid {role} partitions were provided.")

    return partitions


def _normalize_test_subset_reference_partitions(
    partition_spec: Optional[str],
) -> Tuple[str, ...]:
    if partition_spec is None:
        return ("train",)

    partitions = tuple(_parse_partition_spec(partition_spec, role="test subset reference"))
    if partitions not in {("train",), ("train", "val")}:
        raise ValueError(
            "test_subset_reference_partitions must be one of: "
            f"{', '.join(TEST_SUBSET_REFERENCE_CHOICES)}."
        )
    return partitions


def _combine_named_datasets(
    datasets_by_partition: Dict[str, ProteinDataset],
    partitions: Iterable[str],
) -> ProteinDataset:
    ordered_partitions = list(partitions)
    if not ordered_partitions:
        return ProteinDataset()

    if len(ordered_partitions) == 1:
        return datasets_by_partition[ordered_partitions[0]]

    combined = ProteinDataset()
    combined.records = {}
    combined.metadata = {}
    for partition in ordered_partitions:
        dataset = datasets_by_partition[partition]
        combined.records.update(dataset.records)
        combined.metadata.update(getattr(dataset, "metadata", {}) or {})
    return combined


def _classify_temporal_similarity_bucket(
    *,
    is_nk: bool,
    is_lk: bool,
    seq_similarity: float,
    tm_score: float,
) -> str:
    if is_lk:
        return "LK"

    if not is_nk:
        return "NK_intermediate"

    seq = _normalize_similarity_score(seq_similarity)
    struct = float(tm_score)

    if seq >= TEMPORAL_NK_SEQ_EASY_MIN or struct >= TEMPORAL_NK_STRUCT_EASY_MIN:
        return "NK_easy"

    if seq < TEMPORAL_NK_SEQ_REMOTE_MAX:
        if struct >= TEMPORAL_NK_STRUCT_REMOTE_MIN:
            return "NK_remote"
        return "NK_hard"

    return "NK_intermediate"


def _classify_similarity_bucket(
    *,
    seq_similarity: float,
    tm_score: float,
) -> str:
    """
    Non-temporal analogue of _classify_temporal_similarity_bucket().

    Uses the same sequence and structure thresholds as the temporal NK
    buckets, but without LK/NK branching.
    """
    seq = _normalize_similarity_score(seq_similarity)
    struct = float(tm_score)

    if seq >= TEMPORAL_NK_SEQ_EASY_MIN or struct >= TEMPORAL_NK_STRUCT_EASY_MIN:
        return "easy"

    if seq < TEMPORAL_NK_SEQ_REMOTE_MAX:
        if struct >= TEMPORAL_NK_STRUCT_REMOTE_MIN:
            return "remote"
        return "hard"

    return "intermediate"


def _dataset_size(dataset: Optional[ProteinDataset]) -> int:
    return len(dataset.records) if dataset is not None else 0


def _enforce_monotonic_threshold_subsets(raw_subsets: Dict[float, Set[str]]) -> Dict[float, Set[str]]:
    """
    Enforce lt_low ⊆ lt_high across ascending thresholds.
    """
    enforced_subsets: Dict[float, Set[str]] = {}
    cumulative: Optional[Set[str]] = None

    for threshold in sorted(raw_subsets):
        current = set(raw_subsets[threshold])
        if cumulative is None:
            enforced_subsets[threshold] = current
            cumulative = current.copy()
            continue

        enforced = current | cumulative
        enforced_subsets[threshold] = enforced
        cumulative = enforced

    return enforced_subsets


# -----------------------------
# Backward-compat metadata policy
# -----------------------------
class SplitLabelPolicy:
    """
    Ensures backward compatibility with manager.get_split_records() that reads:
        rec.metadata["split"] == "train"/"val"/"test"

    Also stores richer split-specific metadata under:
        rec.metadata["splits"][split_type.value] = {...}
    """

    SPLIT_KEY_BACKCOMPAT = "split"      # manager expects this
    SPLITS_NAMESPACE_KEY = "splits"     # new style

    @staticmethod
    def ensure_metadata(rec: ProteinRecord) -> Dict[str, Any]:
        meta = getattr(rec, "metadata", None)
        if meta is None:
            rec.metadata = {}
            meta = rec.metadata
        return meta

    @classmethod
    def get_split_namespace(cls, rec: ProteinRecord, split_type: SplitType) -> Dict[str, Any]:
        meta = cls.ensure_metadata(rec)
        splits = meta.setdefault(cls.SPLITS_NAMESPACE_KEY, {})
        return splits.setdefault(split_type.value, {})

    @classmethod
    def mark_dataset(
        cls,
        dataset: ProteinDataset,
        split_type: SplitType,
        partition: Literal["train", "val", "test"],
        subset: Optional[str] = None,
    ) -> None:
        """
        - Always writes rec.metadata["split"] = partition  (backward compat)
        - Writes rec.metadata["splits"][split_type.value]["partition"] = partition
        - Optionally writes subset name
        """
        for rec in dataset.records.values():
            meta = cls.ensure_metadata(rec)

            # Backward-compatible label (what your manager reads)
            meta[cls.SPLIT_KEY_BACKCOMPAT] = partition

            # Namespaced split meta (richer)
            smeta = cls.get_split_namespace(rec, split_type)
            smeta["partition"] = partition
            if subset is not None:
                smeta["subset"] = subset


# -----------------------------
# Base strategy
# -----------------------------
class BaseSplitStrategy(ABC):
    """
    Strategy is:
      - IO-free (no loading/saving inside)
      - in-memory ProteinDataset in, SplitResult out
      - Hydra-friendly: instantiate class from config, pass context from runner
    """

    split_type: ClassVar[SplitType]

    def __init__(self, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        self.test_ratio = float(test_ratio)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)

        # outputs (populated after run)
        self.train_dataset: ProteinDataset = ProteinDataset()
        self.val_dataset: ProteinDataset = ProteinDataset()
        self.test_dataset: ProteinDataset = ProteinDataset()
        self.test_subsets: Dict[str, ProteinDataset] = {}

    @staticmethod
    def three_way_split_ids(
        ids: List[str],
        test_ratio: float,
        val_ratio: float,
        seed: int,
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Deterministic: first carve test, then carve val from remaining.
        """
        min_required = 1 + int(test_ratio > 0) + int(val_ratio > 0)
        if len(ids) < min_required:
            raise ValueError(
                f"Dataset too small to split: need at least {min_required} items, got {len(ids)}."
            )

        # split out test
        if test_ratio > 0:
            train_val_ids, test_ids = train_test_split(ids, test_size=test_ratio, random_state=seed)
        else:
            train_val_ids, test_ids = ids, []

        # split out val from remaining
        if val_ratio > 0 and len(train_val_ids) > 1:
            adjusted_val = val_ratio / (1.0 - test_ratio) if (1.0 - test_ratio) > 0 else val_ratio
            train_ids, val_ids = train_test_split(train_val_ids, test_size=adjusted_val, random_state=seed)
        else:
            train_ids, val_ids = train_val_ids, []

        return list(train_ids), list(val_ids), list(test_ids)

    @staticmethod
    def _is_subset_only_context(context: Optional[SplitContext]) -> bool:
        if context is None:
            return False
        return context.similarity_dataset is not None

    def _resolve_similarity_context(
        self,
        dataset: ProteinDataset,
        context: SplitContext,
    ) -> Tuple[ProteinDataset, ProteinDataset]:
        """
        Reuse an existing reference dataset without re-dividing the input dataset.

        In subset-only mode:
        - `dataset` is the dataset being subsetted
        - `context.similarity_dataset` is the reference dataset used to compute similarity
        """
        if context.similarity_dataset is None:
            raise ValueError(
                f"{self.__class__.__name__} subset-only mode requires context.similarity_dataset."
            )
        return context.similarity_dataset, dataset

    def get_test_subset_reference_partitions(self) -> Tuple[str, ...]:
        return ("train",)

    def build_test_subset_reference_dataset(
        self,
        train_dataset: ProteinDataset,
        val_dataset: ProteinDataset,
    ) -> ProteinDataset:
        return train_dataset

    @staticmethod
    def _subset_only_reference_partitions(context: Optional[SplitContext]) -> Tuple[str, ...]:
        if context is not None and context.similarity_partitions:
            return tuple(context.similarity_partitions)
        return ("train",)

    @abstractmethod
    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        ...

    def _finalize_and_label(self) -> SplitResult:
        # label primary splits
        SplitLabelPolicy.mark_dataset(self.train_dataset, self.split_type, "train")
        SplitLabelPolicy.mark_dataset(self.val_dataset, self.split_type, "val")
        SplitLabelPolicy.mark_dataset(self.test_dataset, self.split_type, "test")

        # label test subsets (partition=test + subset name)
        for subset_name, subset_ds in (self.test_subsets or {}).items():
            SplitLabelPolicy.mark_dataset(subset_ds, self.split_type, "test", subset=subset_name)

        return SplitResult(
            train=self.train_dataset,
            val=self.val_dataset,
            test=self.test_dataset,
            test_subsets=self.test_subsets or {},
            split_type=self.split_type,
        )


# -----------------------------
# Random split
# -----------------------------
class RandomSplit(BaseSplitStrategy):
    split_type = SplitType.RANDOM

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        all_ids = dataset.get_protein_ids()
        train_ids, val_ids, test_ids = self.three_way_split_ids(all_ids, self.test_ratio, self.val_ratio, self.seed)

        self.train_dataset = dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset = dataset.filter_by_protein_ids(val_ids, inplace=False) if val_ids else ProteinDataset()
        self.test_dataset = dataset.filter_by_protein_ids(test_ids, inplace=False) if test_ids else ProteinDataset()

        logger.info(
            "[RandomSplit] "
            f"train={len(self.train_dataset.records)} "
            f"val={len(self.val_dataset.records)} "
            f"test={len(self.test_dataset.records)}"
        )
        return self._finalize_and_label()


# -----------------------------
# Species split (train/val on source species, test on target species)
# -----------------------------
class SpeciesSplit(BaseSplitStrategy):
    split_type = SplitType.SPECIES

    # Common aliases mapped to NCBI taxonomy IDs.
    COMMON_SPECIES_ALIASES: ClassVar[Dict[str, str]] = {
        "human": "9606",
        "homo sapiens": "9606",
        "mouse": "10090",
        "mus musculus": "10090",
        "rat": "10116",
        "rattus norvegicus": "10116",
        "zebrafish": "7955",
        "danio rerio": "7955",
        "fruit fly": "7227",
        "drosophila melanogaster": "7227",
        "arabidopsis": "3702",
        "arabidopsis thaliana": "3702",
        "yeast": "559292",
        "saccharomyces cerevisiae": "559292",
        "ecoli": "562",
        "e. coli": "562",
        "escherichia coli": "562",
    }

    def __init__(
        self,
        species: str,
        test_species: Optional[str | List[str]] = None,
        test_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        super().__init__(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
        self.species = species
        self.test_species = test_species

    @staticmethod
    def _norm(text: Any) -> str:
        if text is None:
            return ""
        s = str(text).strip().lower()
        s = s.replace("_", " ").replace("-", " ")
        s = re.sub(r"\s+", " ", s)
        return s

    @staticmethod
    def _tokenize_species(raw: Optional[str | List[str]]) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, list):
            parts: List[str] = []
            for item in raw:
                parts.extend([p.strip() for p in str(item).split(",") if p.strip()])
            return parts
        return [p.strip() for p in str(raw).split(",") if p.strip()]

    def _build_taxonomy_index(self, dataset: ProteinDataset) -> Tuple[Dict[str, Set[str]], Set[str]]:
        """
        Build a lookup from taxonomy tokens -> protein IDs.
        Tokens include taxon_id, taxon_name and known aliases present in this dataset.
        """
        token_to_uids: Dict[str, Set[str]] = defaultdict(set)
        known_taxon_ids: Set[str] = set()

        # Reverse alias map to add aliases for records that have recognized tax IDs.
        id_to_aliases: Dict[str, Set[str]] = defaultdict(set)
        for alias, tax_id in self.COMMON_SPECIES_ALIASES.items():
            id_to_aliases[tax_id].add(self._norm(alias))

        for uid, rec in dataset.records.items():
            tax_id = self._norm(rec.taxon_id)
            tax_name = self._norm(rec.taxon_name)

            if tax_id:
                known_taxon_ids.add(tax_id)
                token_to_uids[tax_id].add(uid)
                for alias in id_to_aliases.get(tax_id, set()):
                    token_to_uids[alias].add(uid)

            if tax_name:
                token_to_uids[tax_name].add(uid)

        return token_to_uids, known_taxon_ids

    def _resolve_tokens_to_uids(
        self,
        tokens: List[str],
        token_to_uids: Dict[str, Set[str]],
        known_taxon_ids: Set[str],
        role: str,
    ) -> Set[str]:
        resolved: Set[str] = set()
        available_tokens = sorted([k for k, v in token_to_uids.items() if v])

        for raw_token in tokens:
            token = self._norm(raw_token)
            if not token:
                continue

            if token in token_to_uids:
                resolved.update(token_to_uids[token])
                continue

            # If token is a known alias -> taxon_id, use it when that ID exists in this dataset.
            alias_tax_id = self.COMMON_SPECIES_ALIASES.get(token)
            if alias_tax_id and alias_tax_id in known_taxon_ids:
                resolved.update(token_to_uids.get(alias_tax_id, set()))
                continue

            # Fallback: unique fuzzy match across known tokens.
            fuzzy_matches = [k for k in available_tokens if token in k]
            if len(fuzzy_matches) == 1:
                resolved.update(token_to_uids[fuzzy_matches[0]])
                continue

            if len(fuzzy_matches) > 1:
                raise ValueError(
                    f"Ambiguous {role} '{raw_token}'. Matches: {fuzzy_matches[:8]}. "
                    "Please provide a taxon ID or exact species name."
                )

            raise ValueError(
                f"Could not resolve {role} '{raw_token}'. "
                f"Available taxonomy tokens include: {available_tokens[:12]}"
            )

        return resolved

    @staticmethod
    def _subset_name_for_taxon(rec: ProteinRecord) -> str:
        token = str(rec.taxon_id).strip() if rec.taxon_id else (str(rec.taxon_name).strip() if rec.taxon_name else "unknown")
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", token).strip("_") or "unknown"
        return f"taxon_{safe}"

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        token_to_uids, known_taxon_ids = self._build_taxonomy_index(dataset)
        if not token_to_uids:
            raise ValueError("SpeciesSplit requires taxon_id or taxon_name in ProteinRecord metadata.")

        source_tokens = self._tokenize_species(self.species)
        if not source_tokens:
            raise ValueError("SpeciesSplit requires non-empty 'species'.")

        source_uids = self._resolve_tokens_to_uids(source_tokens, token_to_uids, known_taxon_ids, role="species")
        if not source_uids:
            raise ValueError("No proteins matched --species selection.")

        test_tokens = self._tokenize_species(self.test_species)
        if test_tokens:
            target_uids = self._resolve_tokens_to_uids(test_tokens, token_to_uids, known_taxon_ids, role="test_species")
        else:
            # If no explicit test species is provided, use every non-source taxon as test.
            all_known_tax_uids: Set[str] = set()
            for tax_token, uids in token_to_uids.items():
                if tax_token in known_taxon_ids:
                    all_known_tax_uids.update(uids)
            target_uids = all_known_tax_uids - source_uids

        overlap = source_uids & target_uids
        if overlap:
            raise ValueError(
                "Source species and test species overlap. "
                "Please provide disjoint species selections."
            )
        if not target_uids:
            raise ValueError("No proteins matched --test-species selection.")

        source_ids = sorted(source_uids)
        if self.val_ratio > 0 and len(source_ids) > 1:
            train_ids, val_ids = train_test_split(
                source_ids,
                test_size=self.val_ratio,
                random_state=self.seed,
            )
        else:
            train_ids, val_ids = source_ids, []

        test_ids = sorted(target_uids)

        self.train_dataset = dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset = dataset.filter_by_protein_ids(val_ids, inplace=False) if val_ids else ProteinDataset()
        self.test_dataset = dataset.filter_by_protein_ids(test_ids, inplace=False)

        # Stratify test by taxon to make per-species evaluation easy.
        subset_to_ids: Dict[str, List[str]] = defaultdict(list)
        for uid, rec in self.test_dataset.records.items():
            subset_to_ids[self._subset_name_for_taxon(rec)].append(uid)

        self.test_subsets = {
            name: dataset.filter_by_protein_ids(ids, inplace=False)
            for name, ids in subset_to_ids.items()
        }

        source_tax_tokens = [self._norm(t) for t in source_tokens]
        target_tax_tokens = [self._norm(t) for t in test_tokens] if test_tokens else ["all_non_source_taxa"]

        for rec in self.train_dataset.records.values():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["group"] = "source"
            smeta["source_species"] = source_tax_tokens
            smeta["target_species"] = target_tax_tokens
            smeta["record_taxon_id"] = rec.taxon_id
            smeta["record_taxon_name"] = rec.taxon_name

        for rec in self.val_dataset.records.values():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["group"] = "source"
            smeta["source_species"] = source_tax_tokens
            smeta["target_species"] = target_tax_tokens
            smeta["record_taxon_id"] = rec.taxon_id
            smeta["record_taxon_name"] = rec.taxon_name

        for rec in self.test_dataset.records.values():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["group"] = "target"
            smeta["source_species"] = source_tax_tokens
            smeta["target_species"] = target_tax_tokens
            smeta["record_taxon_id"] = rec.taxon_id
            smeta["record_taxon_name"] = rec.taxon_name
            smeta["subset"] = self._subset_name_for_taxon(rec)

        logger.info(
            "[SpeciesSplit] "
            f"train={len(self.train_dataset.records)} "
            f"val={len(self.val_dataset.records)} "
            f"test={len(self.test_dataset.records)} "
            f"source={source_tax_tokens} "
            f"target={target_tax_tokens}"
        )

        return self._finalize_and_label()


# -----------------------------
# Temporal split (t0 -> t1)
# -----------------------------
class TemporalSplit(BaseSplitStrategy):
    split_type = SplitType.TEMPORAL

    # Evidence codes that count as experimental. Default: the CAFA 5 rule, which counts the
    # high-throughput codes (HTP, HDA, HMP, HGI, HEP) both as prior knowledge and as new
    # annotations.
    EXP_CODES: ClassVar[frozenset[str]] = frozenset({
        "EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC",
        "HTP", "HDA", "HMP", "HGI", "HEP",
    })
    # The CAFA 2 rule (no high-throughput codes), used by the profuse-cafa5 releases before the
    # 2026-11 final release. Pass it as ``exp_codes`` to reproduce their NK/LK assignment.
    CAFA2_EXP_CODES: ClassVar[frozenset[str]] = frozenset({
        "EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC",
    })
    ASPECTS: ClassVar[tuple[str, ...]] = ("MFO", "BPO", "CCO")

    def __init__(
        self,
        test_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42,
        exp_codes: Optional[Iterable[str]] = None,
    ):
        """``exp_codes``: evidence codes that count as experimental for NK/LK and for the evaluation
        annotations. Default ``EXP_CODES`` (the CAFA 5 rule, 13 codes); ``CAFA2_EXP_CODES`` gives
        the earlier 8-code rule."""
        super().__init__(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
        self.exp_codes: Set[str] = set(exp_codes) if exp_codes is not None else set(self.EXP_CODES)

    def _is_exp(self, ann) -> bool:
        return bool(ann.evidence_code) and any(code in self.exp_codes for code in ann.evidence_code)

    def _exp_terms_by_aspect(self, records: Dict[str, ProteinRecord]) -> Dict[str, Dict[str, Set[str]]]:
        out: Dict[str, Dict[str, Set[str]]] = {}
        for uid, rec in records.items():
            per_aspect: Dict[str, Set[str]] = {a: set() for a in self.ASPECTS}
            for ann in rec.go_annotations:
                if ann.aspect is None or ann.aspect not in self.ASPECTS:
                    continue
                if self._is_exp(ann):
                    per_aspect[ann.aspect].add(ann.term_id)
            out[uid] = per_aspect
        return out

    def _classify_interval(
        self,
        prev_ds: ProteinDataset,
        new_ds: ProteinDataset,
    ) -> Tuple[ProteinDataset, Dict[str, Dict[str, Any]], Set[str], Set[str], Dict[str, Set[str]], Dict[str, Set[str]]]:
        prev_ids = set(prev_ds.get_protein_ids())
        new_ids = set(new_ds.get_protein_ids())

        exp_prev = self._exp_terms_by_aspect(prev_ds.records)
        exp_new = self._exp_terms_by_aspect(new_ds.records)

        NK_ids: Set[str] = set()
        LK_ids: Set[str] = set()
        nk_aspects: Dict[str, Set[str]] = defaultdict(set)
        lk_aspects: Dict[str, Set[str]] = defaultdict(set)

        interval_ds = ProteinDataset()

        def _add_new_exp(uid: str, aspect: str) -> None:
            """Add to the interval record the aspect's experimental annotations whose terms were not
            experimental before the interval. The record starts without annotations: copying the whole
            newer record would make annotations known before the interval (other aspects of LK proteins,
            a val protein's val terms, non-experimental ones) evaluation targets."""
            rec = interval_ds.records.get(uid)
            if rec is None:
                rec = copy.deepcopy(dataclasses.replace(new_ds.records[uid], go_annotations=[]))
                interval_ds.add_record(rec)
            new_terms = exp_new[uid][aspect] - exp_prev.get(uid, {}).get(aspect, set())
            existing = {(ann.aspect, ann.term_id, tuple(ann.evidence_code or ())) for ann in rec.go_annotations}
            for ann in new_ds.records[uid].go_annotations:
                key = (ann.aspect, ann.term_id, tuple(ann.evidence_code or ()))
                if ann.aspect == aspect and ann.term_id in new_terms and self._is_exp(ann) and key not in existing:
                    rec.go_annotations.append(copy.deepcopy(ann))
                    existing.add(key)

        for aspect in self.ASPECTS:
            # brand-new at t1
            for uid in (new_ids - prev_ids):
                if not exp_new[uid][aspect]:
                    continue
                _add_new_exp(uid, aspect)
                NK_ids.add(uid)
                nk_aspects[uid].add(aspect)

            # present at both
            for uid in (new_ids & prev_ids):
                had_exp_here = bool(exp_prev[uid][aspect])
                had_exp_other = any(exp_prev[uid][a] for a in self.ASPECTS if a != aspect)
                gained_new = bool(exp_new[uid][aspect] - exp_prev[uid][aspect])
                if not gained_new:
                    continue

                if (not had_exp_here) and (not had_exp_other):
                    _add_new_exp(uid, aspect)
                    NK_ids.add(uid)
                    nk_aspects[uid].add(aspect)

                elif (not had_exp_here) and had_exp_other:
                    # LK: only the new experimental terms of the newly annotated aspect
                    _add_new_exp(uid, aspect)
                    LK_ids.add(uid)
                    lk_aspects[uid].add(aspect)

        per_uid_info: Dict[str, Dict[str, Any]] = {}
        for uid in interval_ds.get_protein_ids():
            per_uid_info[uid] = {
                "is_nk": uid in NK_ids,
                "is_lk": uid in LK_ids,
                "nk_aspects": sorted(list(nk_aspects.get(uid, set()))),
                "lk_aspects": sorted(list(lk_aspects.get(uid, set()))),
            }

        return interval_ds, per_uid_info, NK_ids, LK_ids, nk_aspects, lk_aspects

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        if context is None or context.dataset_t1 is None:
            raise ValueError("TemporalSplit requires context.dataset_t1 (t1 release ProteinDataset).")

        t0 = dataset
        t1 = context.dataset_t1

        test_ds, test_info, NK_ids, LK_ids, nk_aspects, lk_aspects = self._classify_interval(t0, t1)
        self.test_dataset = test_ds
        self.test_subsets = {
            "NK": self.test_dataset.filter_by_protein_ids(sorted(NK_ids), inplace=False) if NK_ids else ProteinDataset(),
            "LK": self.test_dataset.filter_by_protein_ids(sorted(LK_ids), inplace=False) if LK_ids else ProteinDataset(),
        }

        # train: t0 minus any test ids (if they exist at t0)
        train_ids = list(set(t0.get_protein_ids()) - set(test_info.keys()))
        self.train_dataset = t0.filter_by_protein_ids(train_ids, inplace=False)

        # val slice
        if self.val_ratio > 0 and len(self.train_dataset.records) > 1:
            tr_ids, val_ids = train_test_split(
                self.train_dataset.get_protein_ids(),
                test_size=self.val_ratio,
                random_state=self.seed,
            )
            self.val_dataset = self.train_dataset.filter_by_protein_ids(val_ids, inplace=False)
            self.train_dataset = self.train_dataset.filter_by_protein_ids(tr_ids, inplace=False)
        else:
            self.val_dataset = ProteinDataset()

        # Store NK/LK details into namespaced temporal metadata
        for uid, rec in self.test_dataset.records.items():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["interval"] = "t0_t1"
            smeta.update(test_info[uid])

        def _count_by_aspect(d: Dict[str, Set[str]], aspect: str) -> int:
            return sum(1 for _, aspects in d.items() if aspect in aspects)

        logger.info(
            "[TemporalSplit] "
            f"train={len(self.train_dataset.records)} "
            f"val={len(self.val_dataset.records)} "
            f"test_total={len(self.test_dataset.records)} "
            f"NK={len(NK_ids)}(MFO={_count_by_aspect(nk_aspects,'MFO')},BPO={_count_by_aspect(nk_aspects,'BPO')},CCO={_count_by_aspect(nk_aspects,'CCO')}) "
            f"LK={len(LK_ids)}(MFO={_count_by_aspect(lk_aspects,'MFO')},BPO={_count_by_aspect(lk_aspects,'BPO')},CCO={_count_by_aspect(lk_aspects,'CCO')}) "
            f"subsets(NK={len(self.test_subsets['NK'].records)},LK={len(self.test_subsets['LK'].records)})"
        )

        return self._finalize_and_label()


# -----------------------------
# Three-way temporal split (t0->t1 val, t1->t2 test)
# -----------------------------
class ThreeWayTemporalSplit(TemporalSplit):
    split_type = SplitType.THREE_WAY_TEMPORAL

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        if context is None or context.dataset_t1 is None or context.dataset_t2 is None:
            raise ValueError("ThreeWayTemporalSplit requires context.dataset_t1 (t1) and context.dataset_t2 (t2).")

        t0 = dataset
        t1 = context.dataset_t1
        t2 = context.dataset_t2

        # val: t0->t1
        val_ds, val_info, val_NK, val_LK, val_nk_aspects, val_lk_aspects = self._classify_interval(t0, t1)
        # test: t1->t2
        test_ds, test_info, test_NK, test_LK, test_nk_aspects, test_lk_aspects = self._classify_interval(t1, t2)

        self.val_dataset = val_ds
        self.test_dataset = test_ds
        self.test_subsets = {
            "NK": self.test_dataset.filter_by_protein_ids(sorted(test_NK), inplace=False) if test_NK else ProteinDataset(),
            "LK": self.test_dataset.filter_by_protein_ids(sorted(test_LK), inplace=False) if test_LK else ProteinDataset(),
        }

        # train: t0 minus anything that becomes eval target (val or test) IF present at t0
        eval_ids = set(val_info.keys()) | set(test_info.keys())
        train_ids = list(set(t0.get_protein_ids()) - eval_ids)
        self.train_dataset = t0.filter_by_protein_ids(train_ids, inplace=False)

        # annotate namespaced metadata (interval, NK/LK)
        for uid, rec in self.val_dataset.records.items():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["interval"] = "t0_t1"
            smeta.update(val_info[uid])

        for uid, rec in self.test_dataset.records.items():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["interval"] = "t1_t2"
            smeta.update(test_info[uid])

        def _count_by_aspect(d: Dict[str, Set[str]], aspect: str) -> int:
            return sum(1 for _, aspects in d.items() if aspect in aspects)

        logger.info(
            "[ThreeWayTemporalSplit] "
            f"train={len(self.train_dataset.records)} "
            f"val={len(self.val_dataset.records)}(NK={len(val_NK)},LK={len(val_LK)}) "
            f"test={len(self.test_dataset.records)}(NK={len(test_NK)},LK={len(test_LK)}) "
            f"val_NK_MFO={_count_by_aspect(val_nk_aspects,'MFO')} "
            f"test_NK_MFO={_count_by_aspect(test_nk_aspects,'MFO')} "
            f"subsets(NK={len(self.test_subsets['NK'].records)},LK={len(self.test_subsets['LK'].records)})"
        )

        return self._finalize_and_label()


# -----------------------------
# Sequence similarity split (CD-HIT/MMseqs clustering + test subsets)
# -----------------------------
class SequenceSimilaritySplit(BaseSplitStrategy):
    split_type = SplitType.SEQUENCE_SIMILARITY
    SUPPORTED_BACKENDS: ClassVar[Set[str]] = {"cdhit", "mmseqs"}

    def __init__(
        self,
        thresholds: List[float],
        test_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42,
        n_jobs: int = 8,
        sequence_backend: str = "mmseqs",
        test_subset_reference_partitions: str = "train",
    ):
        super().__init__(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
        self.thresholds = _normalize_similarity_thresholds(thresholds)
        self.max_threshold = max(self.thresholds)
        self.min_threshold = min(self.thresholds)
        self.n_jobs = int(n_jobs)
        backend = str(sequence_backend).strip().lower()
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported sequence similarity backend '{sequence_backend}'. "
                f"Expected one of: {', '.join(sorted(self.SUPPORTED_BACKENDS))}."
            )
        self.sequence_backend = backend
        self.test_subset_reference_partitions = _normalize_test_subset_reference_partitions(
            test_subset_reference_partitions
        )

    def get_test_subset_reference_partitions(self) -> Tuple[str, ...]:
        return self.test_subset_reference_partitions

    def build_test_subset_reference_dataset(
        self,
        train_dataset: ProteinDataset,
        val_dataset: ProteinDataset,
    ) -> ProteinDataset:
        return _combine_named_datasets(
            {"train": train_dataset, "val": val_dataset},
            self.test_subset_reference_partitions,
        )

    def _build_test_subsets(
        self,
        reference_dataset: ProteinDataset,
        test_dataset: ProteinDataset,
    ) -> Tuple[
        Dict[str, ProteinDataset],
        Dict[float, Set[str]],
        Dict[str, float],
        Dict[str, float],
        Dict[str, str],
    ]:
        reference_seqs = {
            uid: seq
            for uid, seq in reference_dataset.get_sequences().items()
            if seq and seq.strip()
        }
        test_seqs = {
            uid: seq
            for uid, seq in test_dataset.get_sequences().items()
            if seq and seq.strip()
        }
        logger.info(
            "[SequenceSimilaritySplit] Building test subsets thresholds=%s "
            "reference_sequences=%d/%d test_sequences=%d/%d",
            _format_similarity_thresholds(self.thresholds),
            len(reference_seqs),
            len(reference_dataset.records),
            len(test_seqs),
            len(test_dataset.records),
        )
        if not reference_seqs:
            logger.warning(
                "[SequenceSimilaritySplit] Reference dataset has no sequences. "
                "All test proteins with sequences will be treated as novel to the reference set."
            )

        missing_test_sequences = sorted(set(test_dataset.get_protein_ids()) - set(test_seqs))
        if missing_test_sequences:
            logger.warning(
                "[SequenceSimilaritySplit] %d test proteins have no sequence and will not "
                "appear in similarity subsets: %s",
                len(missing_test_sequences),
                missing_test_sequences[:10],
            )

        raw_subsets: Dict[float, Set[str]] = {}
        max_similarity_to_reference: Dict[str, float] = {}
        uid_to_difficulty_bucket: Dict[str, str] = {}
        if self.sequence_backend == "mmseqs":
            if not reference_seqs:
                max_identity = {uid: 0.0 for uid in test_seqs}
            else:
                logger.info(
                    "[SequenceSimilaritySplit] Computing MMseqs max identity to reference once at threshold >= %.2f ...",
                    self.min_threshold,
                )
                max_identity = compute_mmseqs_max_similarity_to_train(
                    train_seqs=reference_seqs,
                    test_seqs=test_seqs,
                    threshold=self.min_threshold,
                    n_jobs=self.n_jobs,
                )
            max_similarity_to_reference = {
                uid: float(max_identity.get(uid, 0.0))
                for uid in test_seqs
            }
            for threshold in self.thresholds:
                raw_subsets[threshold] = {
                    uid
                    for uid, sim in max_similarity_to_reference.items()
                    if sim < threshold
                }
        else:
            for threshold in self.thresholds:
                logger.info(
                    "[SequenceSimilaritySplit] Filtering test proteins by similarity to reference at threshold < %.2f ...",
                    threshold,
                )
                filtered = filter_by_similarity(
                    train_seqs=reference_seqs,
                    test_seqs=test_seqs,
                    threshold=threshold,
                    n_jobs=self.n_jobs,
                    backend=self.sequence_backend,
                )
                raw_subsets[threshold] = set(filtered)

        logger.info(
            "[SequenceSimilaritySplit] Raw subset sizes before enforcing monotonicity: %s",
            _format_threshold_set_sizes(self.thresholds, raw_subsets),
        )
        enforced_subsets = _enforce_monotonic_threshold_subsets(raw_subsets)
        logger.info(
            "[SequenceSimilaritySplit] Raw subset sizes after enforcing monotonicity: %s",
            _format_threshold_set_sizes(self.thresholds, enforced_subsets),
        )

        subsets: Dict[str, ProteinDataset] = {}
        uid_to_min_threshold: Dict[str, float] = {}
        for threshold in self.thresholds:
            subset_name = f"lt_{_threshold_percent_label(threshold)}"
            subset_ids = sorted(enforced_subsets[threshold])
            subsets[subset_name] = (
                test_dataset.filter_by_protein_ids(subset_ids, inplace=False)
                if subset_ids else ProteinDataset()
            )
            for uid in subset_ids:
                uid_to_min_threshold.setdefault(uid, threshold)

        if self.sequence_backend == "mmseqs":
            difficulty_members, uid_to_difficulty_bucket = _build_difficulty_bucket_members(
                max_similarity_to_reference,
                prefix="seq",
            )
            for subset_name in SEQ_DIFFICULTY_SUBSET_NAMES:
                subset_ids = sorted(difficulty_members[subset_name])
                subsets[subset_name] = (
                    test_dataset.filter_by_protein_ids(subset_ids, inplace=False)
                    if subset_ids else ProteinDataset()
                )
            logger.info(
                "[SequenceSimilaritySplit] Difficulty buckets: %s",
                _format_named_subset_sizes(SEQ_DIFFICULTY_SUBSET_NAMES, subsets),
            )

        logger.info(
            "[SequenceSimilaritySplit] Built %d test subsets covering %d/%d proteins: %s",
            len(subsets),
            len(uid_to_min_threshold),
            len(test_dataset.records),
            " ".join(
                part for part in [
                    _format_test_subset_sizes(self.thresholds, subsets),
                    _format_named_subset_sizes(SEQ_DIFFICULTY_SUBSET_NAMES, subsets)
                    if self.sequence_backend == "mmseqs" else "",
                ]
                if part
            ),
        )

        return (
            subsets,
            enforced_subsets,
            uid_to_min_threshold,
            max_similarity_to_reference,
            uid_to_difficulty_bucket,
        )

    def _annotate_test_metadata(
        self,
        enforced_subsets: Dict[float, Set[str]],
        uid_to_min_threshold: Dict[str, float],
        *,
        max_similarity_to_reference: Optional[Dict[str, float]] = None,
        uid_to_difficulty_bucket: Optional[Dict[str, str]] = None,
        reference_partitions: Optional[Tuple[str, ...]] = None,
    ) -> None:
        for uid, rec in self.test_dataset.records.items():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["thresholds"] = [
                threshold for threshold in self.thresholds if uid in enforced_subsets[threshold]
            ]
            smeta["min_threshold"] = uid_to_min_threshold.get(uid)
            smeta["max_threshold"] = self.max_threshold
            if reference_partitions is not None:
                smeta["reference_partitions"] = list(reference_partitions)
            if max_similarity_to_reference is not None:
                max_similarity = max_similarity_to_reference.get(uid)
                smeta["seq_max_to_reference"] = max_similarity
                if reference_partitions == ("train",):
                    smeta["seq_max_to_train"] = max_similarity
                else:
                    smeta.pop("seq_max_to_train", None)
            if uid_to_difficulty_bucket is not None:
                smeta["difficulty_bucket"] = uid_to_difficulty_bucket.get(uid)

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        logger.info(
            "[SequenceSimilaritySplit] Starting backend=%s thresholds=%s min_threshold=%.2f "
            "max_threshold=%.2f test_ratio=%.2f val_ratio=%.2f subset_only=%s",
            self.sequence_backend,
            _format_similarity_thresholds(self.thresholds),
            self.min_threshold,
            self.max_threshold,
            self.test_ratio,
            self.val_ratio,
            self._is_subset_only_context(context),
        )

        if self._is_subset_only_context(context):
            assert context is not None
            self.train_dataset, self.test_dataset = self._resolve_similarity_context(
                dataset, context
            )
            self.val_dataset = ProteinDataset()
            reference_partitions = self._subset_only_reference_partitions(context)
            logger.info(
                "[SequenceSimilaritySplit] Subsetting target=%d proteins against reference=%d proteins partitions=%s",
                len(self.test_dataset.records),
                len(self.train_dataset.records),
                ",".join(reference_partitions),
            )
            (
                self.test_subsets,
                enforced_subsets,
                uid_to_min_threshold,
                max_similarity_to_reference,
                uid_to_difficulty_bucket,
            ) = self._build_test_subsets(
                self.train_dataset,
                self.test_dataset,
            )

            self._annotate_test_metadata(
                enforced_subsets,
                uid_to_min_threshold,
                max_similarity_to_reference=max_similarity_to_reference or None,
                uid_to_difficulty_bucket=uid_to_difficulty_bucket or None,
                reference_partitions=reference_partitions,
            )

            logger.info(
                "[SequenceSimilaritySplit] Completed subset-only mode reference=%d test=%d %s",
                len(self.train_dataset.records),
                len(self.test_dataset.records),
                " ".join(
                    part for part in [
                        _format_test_subset_sizes(self.thresholds, self.test_subsets),
                        _format_named_subset_sizes(SEQ_DIFFICULTY_SUBSET_NAMES, self.test_subsets)
                        if self.sequence_backend == "mmseqs" else "",
                    ]
                    if part
                ),
            )
            return self._finalize_and_label()

        sequences = dataset.get_sequences()

        # --- Exclude proteins without sequences ---
        ids_with_seq    = [uid for uid, seq in sequences.items() if seq and seq.strip()]
        ids_without_seq = [uid for uid in sequences if uid not in set(ids_with_seq)]

        if ids_without_seq:
            logger.warning(
                "[SequenceSimilaritySplit] Excluding %d proteins without sequences: %s",
                len(ids_without_seq), ids_without_seq[:10],
            )
        logger.info(
            "[SequenceSimilaritySplit] Using %d/%d proteins with sequences for clustering",
            len(ids_with_seq),
            len(sequences),
        )

        ids = ids_with_seq
        if len(ids) < 3:
            raise ValueError(f"Not enough sequences to split ({len(ids)} with sequences).")

        seq_map: Dict[str, str] = {uid: sequences[uid] for uid in ids}

        # --- Step 1: cluster at MAX threshold for train/val/test split ---
        if self.sequence_backend == "mmseqs":
            pdb2cluster, cluster2pdb = mmseqs_cluster_wrapper(
                ids,
                [seq_map[i] for i in ids],
                threshold=self.max_threshold,
                n_jobs=self.n_jobs,
            )
        else:
            pdb2cluster, cluster2pdb = cdhit_wrapper(
                ids,
                [seq_map[i] for i in ids],
                threshold=self.max_threshold,
                n_jobs=self.n_jobs,
            )

        # ── FIX TEST-1: proteins CD-HIT silently dropped (too short etc.) ──────
        # Any uid that did not appear in pdb2cluster was not written to .clstr.
        # Assign them to train so they are not lost.
        clustered_ids = set(pdb2cluster.keys())
        dropped_ids   = [uid for uid in ids if uid not in clustered_ids]
        if dropped_ids:
            logger.warning(
                "[SequenceSimilaritySplit] %d proteins were not assigned by %s "
                "(for example invalid FASTA parsing or backend omissions). Assigning to train: %s",
                len(dropped_ids),
                self.sequence_backend,
                dropped_ids[:10],
            )

        clusters: List[List[str]] = list(cluster2pdb.values())
        min_clusters = 1 + int(self.test_ratio > 0) + int(self.val_ratio > 0)
        if len(clusters) < min_clusters:
            raise ValueError(
                f"Not enough clusters to split: need at least {min_clusters}, got {len(clusters)}."
            )

        # --- cluster-level train / val / test split ---
        train_clusters, val_clusters, test_clusters = self.three_way_split_ids(
            clusters,
            self.test_ratio,
            self.val_ratio,
            self.seed,
        )

        train_ids     = [u for c in train_clusters for u in c] + dropped_ids  # ← add dropped
        val_ids       = [u for c in val_clusters   for u in c]
        base_test_ids = [u for c in test_clusters  for u in c]

        self.train_dataset = dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset   = (
            dataset.filter_by_protein_ids(val_ids, inplace=False) if val_ids else ProteinDataset()
        )
        base_test_ds = (
            dataset.filter_by_protein_ids(base_test_ids, inplace=False)
            if base_test_ids else ProteinDataset()
        )

        self.test_dataset = base_test_ds
        reference_dataset = self.build_test_subset_reference_dataset(
            self.train_dataset,
            self.val_dataset,
        )
        (
            self.test_subsets,
            enforced_subsets,
            uid_to_min_threshold,
            max_similarity_to_reference,
            uid_to_difficulty_bucket,
        ) = self._build_test_subsets(
            reference_dataset,
            self.test_dataset,
        )
        self._annotate_test_metadata(
            enforced_subsets,
            uid_to_min_threshold,
            max_similarity_to_reference=max_similarity_to_reference or None,
            uid_to_difficulty_bucket=uid_to_difficulty_bucket or None,
            reference_partitions=self.get_test_subset_reference_partitions(),
        )

        logger.info(
            "[SequenceSimilaritySplit] train=%d val=%d test_total=%d subset_reference=%s %s",
            len(self.train_dataset.records),
            len(self.val_dataset.records),
            len(self.test_dataset.records),
            ",".join(self.get_test_subset_reference_partitions()),
            " ".join(
                part for part in [
                    _format_test_subset_sizes(self.thresholds, self.test_subsets),
                    _format_named_subset_sizes(SEQ_DIFFICULTY_SUBSET_NAMES, self.test_subsets)
                    if self.sequence_backend == "mmseqs" else "",
                ]
                if part
            ),
        )

        return self._finalize_and_label()


def _foldseek_all_vs_all(
    foldseek: FoldseekBaseline,
    all_dir: Path,
    work: Path,
    n_prots: int,
) -> List[Tuple[str, str, float]]:
    """
    Foldseek all-vs-all search on files inside *all_dir*.
    Returns (query_id, target_id, similarity) pairs excluding self-hits.
    Similarity is in native Foldseek scale (pident: 0-100, alntmscore: 0-1).
    """
    from profuse.models.baselines.utils import run_command_with_error_handling

    all_db     = str(work / "all_vs_all_db")
    aln_db     = str(work / "all_vs_all_aln")
    tmp_dir    = work / "all_vs_all_tmp"
    result_tsv = work / "all_vs_all_result.tsv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    metric = foldseek.similarity_metric

    run_command_with_error_handling(
        [foldseek.foldseek_exe, "createdb", str(all_dir), all_db],
        "create all-vs-all Foldseek DB",
    )
    target_db = foldseek.prepare_search_target_db(
        all_db,
        operation_name="create padded all-vs-all Foldseek database",
    )
    run_command_with_error_handling(
        foldseek.build_search_command(
            all_db,
            target_db,
            aln_db,
            str(tmp_dir),
            max_seqs=n_prots + 10,
        ),
        "Foldseek all-vs-all search",
    )
    run_command_with_error_handling(
        [
            foldseek.foldseek_exe, "convertalis",
            all_db, target_db, aln_db, str(result_tsv),
            "--format-output", foldseek.outfmt,
        ],
        "Foldseek all-vs-all convertalis",
    )

    idx = foldseek._field_idx
    # pident -> pident, tm_score -> alntmscore, qtm_score -> qtmscore
    sim_field = foldseek._resolve_similarity_field(metric)
    if sim_field is None:
        raise ValueError(f"Foldseek outfmt '{foldseek.outfmt}' has no field for similarity_metric='{metric}'.")
    n_fields = len(foldseek._outfmt_fields)

    pairs: List[Tuple[str, str, float]] = []
    with open(result_tsv) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < n_fields:
                continue
            qid = parts[idx["query"]]
            tid = parts[idx["target"]]
            if qid == tid:
                continue
            try:
                sim = float(parts[idx[sim_field]])
            except (ValueError, KeyError):
                continue
            pairs.append((qid, tid, sim))

    return pairs


# -----------------------------
# Structural similarity split (Foldseek clustering + cluster-level split)
# -----------------------------
class StructuralSimilaritySplit(BaseSplitStrategy):
    split_type = SplitType.STRUCTURAL_SIMILARITY

    def __init__(
        self,
        thresholds: List[float],
        foldseek: FoldseekBaseline,
        test_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42,
        num_workers: int = 8,
        query_suffix: str = ".cif",
        test_subset_reference_partitions: str = "train",
    ):
        super().__init__(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
        self.thresholds = _normalize_similarity_thresholds(thresholds)
        self.max_threshold = max(self.thresholds)

        self.foldseek = foldseek
        self.num_workers = int(num_workers)
        self.query_suffix = str(query_suffix)
        self.test_subset_reference_partitions = _normalize_test_subset_reference_partitions(
            test_subset_reference_partitions
        )

    def get_test_subset_reference_partitions(self) -> Tuple[str, ...]:
        return self.test_subset_reference_partitions

    def build_test_subset_reference_dataset(
        self,
        train_dataset: ProteinDataset,
        val_dataset: ProteinDataset,
    ) -> ProteinDataset:
        return _combine_named_datasets(
            {"train": train_dataset, "val": val_dataset},
            self.test_subset_reference_partitions,
        )

    def _preferred_structure_exts(self) -> Tuple[str, ...]:
        exts = [self.query_suffix, ".cif", ".mmcif", ".pdb", ".bcif"]
        ordered: List[str] = []
        seen: Set[str] = set()
        for ext in exts:
            value = str(ext).strip()
            if not value or value in seen:
                continue
            ordered.append(value)
            seen.add(value)
        return tuple(ordered)

    def _structurable_ids(
        self,
        dataset: ProteinDataset,
        structures_dir: Path,
    ) -> List[str]:
        structurable_ids: List[str] = []
        prefer_exts = self._preferred_structure_exts()
        for uid in dataset.get_protein_ids():
            rec = dataset.records[uid]
            if not getattr(rec, "structures", None):
                continue
            for struct_info in rec.structures.values():
                if resolve_structure_file_path(
                    struct_info,
                    structures_dir,
                    prefer_exts=prefer_exts,
                ) is not None:
                    structurable_ids.append(uid)
                    break
        return structurable_ids

    def _build_test_subsets(
        self,
        reference_dataset: ProteinDataset,
        test_dataset: ProteinDataset,
        *,
        structures_dir: Path,
        metric: str,
        threshold_scale: float,
    ) -> Tuple[
        Dict[str, ProteinDataset],
        Dict[float, Set[str]],
        Dict[str, float],
        Dict[str, float],
        Dict[str, str],
    ]:
        reference_ids = self._structurable_ids(reference_dataset, structures_dir)
        test_ids = self._structurable_ids(test_dataset, structures_dir)
        logger.info(
            "[StructuralSimilaritySplit] Building test subsets thresholds=%s metric=%s "
            "reference_structures=%d/%d test_structures=%d/%d",
            _format_similarity_thresholds(self.thresholds),
            metric,
            len(reference_ids),
            len(reference_dataset.records),
            len(test_ids),
            len(test_dataset.records),
        )

        missing_test_structures = sorted(set(test_dataset.get_protein_ids()) - set(test_ids))
        if missing_test_structures:
            logger.warning(
                "[StructuralSimilaritySplit] %d test proteins have no matching structure and "
                "will not appear in structural subsets: %s",
                len(missing_test_structures),
                missing_test_structures[:10],
            )

        if not test_ids:
            empty_subsets = {
                f"lt_{_threshold_percent_label(threshold)}": ProteinDataset()
                for threshold in self.thresholds
            }
            empty_subsets.update({
                subset_name: ProteinDataset()
                for subset_name in STRUCT_DIFFICULTY_SUBSET_NAMES
            })
            return empty_subsets, {threshold: set() for threshold in self.thresholds}, {}, {}, {}

        max_sim: Dict[str, float]
        if not reference_ids:
            logger.warning(
                "[StructuralSimilaritySplit] No reference proteins have matching structures. "
                "Treating all structurable test proteins as novel to the reference set."
            )
            max_sim = {uid: 0.0 for uid in test_ids}
        else:
            work = Path(self.foldseek.work_dir)
            db_dir = work / "split_train_structs"
            q_dir = work / "split_query_structs"
            db_dir.mkdir(parents=True, exist_ok=True)
            q_dir.mkdir(parents=True, exist_ok=True)
            for directory in (db_dir, q_dir):
                for path in directory.iterdir():
                    try:
                        path.unlink()
                    except Exception:
                        pass

            train_structurable = reference_dataset.filter_by_protein_ids(reference_ids, inplace=False)
            test_structurable = test_dataset.filter_by_protein_ids(test_ids, inplace=False)
            build_uid_structure_symlink_dir(
                train_structurable,
                structures_dir,
                db_dir,
                suffix=self.query_suffix,
                prefer_exts=self._preferred_structure_exts(),
            )
            build_uid_structure_symlink_dir(
                test_structurable,
                structures_dir,
                q_dir,
                suffix=self.query_suffix,
                prefer_exts=self._preferred_structure_exts(),
            )

            self.foldseek.db_input_dir = str(db_dir)
            self.foldseek.query_input_dir = str(q_dir)
            self.foldseek.structure_suffix = self.query_suffix
            self.foldseek.train(train_structurable)
            logger.info(
                "[StructuralSimilaritySplit] Running reference-vs-test Foldseek reference=%d test=%d work_dir=%s",
                len(reference_ids),
                len(test_ids),
                work,
            )

            max_sim = self.foldseek.max_similarity_to_train(
                test_structurable,
                metric=metric,
                num_workers=self.num_workers,
                default=0.0,
            )

        normalized_max_sim = {
            uid: float(max_sim.get(uid, 0.0)) / threshold_scale
            for uid in test_ids
        }

        raw_subsets: Dict[float, Set[str]] = {}
        for threshold in self.thresholds:
            raw_subsets[threshold] = {
                uid for uid, sim in normalized_max_sim.items()
                if sim < threshold
            }

        enforced_subsets = _enforce_monotonic_threshold_subsets(raw_subsets)
        subsets: Dict[str, ProteinDataset] = {}
        uid_to_min_threshold: Dict[str, float] = {}
        for threshold in self.thresholds:
            subset_name = f"lt_{_threshold_percent_label(threshold)}"
            subset_ids = sorted(enforced_subsets[threshold])
            subsets[subset_name] = (
                test_dataset.filter_by_protein_ids(subset_ids, inplace=False)
                if subset_ids else ProteinDataset()
            )
            for uid in subset_ids:
                uid_to_min_threshold.setdefault(uid, threshold)

        difficulty_members, uid_to_difficulty_bucket = _build_difficulty_bucket_members(
            normalized_max_sim,
            prefix="struct",
        )
        for subset_name in STRUCT_DIFFICULTY_SUBSET_NAMES:
            subset_ids = sorted(difficulty_members[subset_name])
            subsets[subset_name] = (
                test_dataset.filter_by_protein_ids(subset_ids, inplace=False)
                if subset_ids else ProteinDataset()
            )
        logger.info(
            "[StructuralSimilaritySplit] Difficulty buckets: %s",
            _format_named_subset_sizes(STRUCT_DIFFICULTY_SUBSET_NAMES, subsets),
        )

        logger.info(
            "[StructuralSimilaritySplit] Built %d test subsets covering %d/%d proteins: %s",
            len(subsets),
            len(uid_to_min_threshold),
            len(test_dataset.records),
            " ".join(
                [
                    _format_test_subset_sizes(self.thresholds, subsets),
                    _format_named_subset_sizes(STRUCT_DIFFICULTY_SUBSET_NAMES, subsets),
                ]
            ),
        )

        return (
            subsets,
            enforced_subsets,
            uid_to_min_threshold,
            normalized_max_sim,
            uid_to_difficulty_bucket,
        )

    def _annotate_test_metadata(
        self,
        *,
        enforced_subsets: Dict[float, Set[str]],
        uid_to_min_threshold: Dict[str, float],
        max_similarity_to_reference: Dict[str, float],
        uid_to_difficulty_bucket: Dict[str, str],
        reference_partitions: Optional[Tuple[str, ...]] = None,
        metric: Optional[str] = None,
    ) -> None:
        for uid, rec in self.test_dataset.records.items():
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            if reference_partitions is not None:
                smeta["reference_partitions"] = list(reference_partitions)
            max_similarity = max_similarity_to_reference.get(uid)
            smeta["struct_max_to_reference"] = max_similarity
            if metric is not None:
                smeta["struct_metric"] = metric  # what struct_max_to_* and the thresholds measure
            if reference_partitions == ("train",):
                smeta["struct_max_to_train"] = max_similarity
            else:
                smeta.pop("struct_max_to_train", None)
            smeta["thresholds"] = [
                threshold for threshold in self.thresholds if uid in enforced_subsets[threshold]
            ]
            smeta["min_threshold"] = uid_to_min_threshold.get(uid)
            smeta["max_threshold"] = self.max_threshold
            smeta["difficulty_bucket"] = uid_to_difficulty_bucket.get(uid)


    # ------------------------------------------------------------------
    # Main split
    # ------------------------------------------------------------------

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        if context is None or context.structures_dir is None:
            raise ValueError("StructuralSimilaritySplit requires context.structures_dir")

        structures_dir = Path(context.structures_dir)
        metric = self.foldseek.similarity_metric
        threshold_scale = 100.0 if metric == "pident" else 1.0
        if metric == "pident":
            logger.warning(
                "[StructuralSimilaritySplit] similarity_metric='pident': clustering and test subsets use the "
                "sequence identity of the Foldseek alignments (thresholds read as identity fractions), not "
                "structural similarity. Use 'qtm_score' (query-normalised TM-score) for structural novelty."
            )
        logger.info(
            "[StructuralSimilaritySplit] Starting thresholds=%s metric=%s "
            "max_threshold=%.2f test_ratio=%.2f val_ratio=%.2f subset_only=%s structures_dir=%s",
            _format_similarity_thresholds(self.thresholds),
            metric,
            self.max_threshold,
            self.test_ratio,
            self.val_ratio,
            self._is_subset_only_context(context),
            structures_dir,
        )

        if self._is_subset_only_context(context):
            self.train_dataset, self.test_dataset = self._resolve_similarity_context(
                dataset, context
            )
            self.val_dataset = ProteinDataset()
            reference_partitions = self._subset_only_reference_partitions(context)
            logger.info(
                "[StructuralSimilaritySplit] Subsetting target=%d proteins against reference=%d proteins partitions=%s",
                len(self.test_dataset.records),
                len(self.train_dataset.records),
                ",".join(reference_partitions),
            )
            (
                self.test_subsets,
                enforced_subsets,
                uid_to_min_threshold,
                max_similarity_to_reference,
                uid_to_difficulty_bucket,
            ) = self._build_test_subsets(
                self.train_dataset,
                self.test_dataset,
                structures_dir=structures_dir,
                metric=metric,
                threshold_scale=threshold_scale,
            )
            self._annotate_test_metadata(
                enforced_subsets=enforced_subsets,
                uid_to_min_threshold=uid_to_min_threshold,
                max_similarity_to_reference=max_similarity_to_reference,
                uid_to_difficulty_bucket=uid_to_difficulty_bucket,
                reference_partitions=reference_partitions,
                metric=metric,
            )

            logger.info(
                "[StructuralSimilaritySplit] Completed subset-only mode reference=%d test=%d %s",
                len(self.train_dataset.records),
                len(self.test_dataset.records),
                " ".join(
                    [
                        _format_test_subset_sizes(self.thresholds, self.test_subsets),
                        _format_named_subset_sizes(STRUCT_DIFFICULTY_SUBSET_NAMES, self.test_subsets),
                    ]
                ),
            )
            return self._finalize_and_label()

        # --- Step 1: Pre-filter proteins with available structure files ---
        available_structure_files: Set[Path] = set()
        for ext in self._preferred_structure_exts():
            available_structure_files.update(structures_dir.glob(f"*{ext}"))
        logger.info(
            "[StructuralSimilaritySplit] Found %d structure files in %s",
            len(available_structure_files),
            structures_dir,
        )

        all_ids = dataset.get_protein_ids()
        structurable_ids = self._structurable_ids(dataset, structures_dir)

        if not structurable_ids:
            raise RuntimeError(
                f"No proteins in dataset have matching structures in {structures_dir}."
            )

        logger.info(
            "Pre-filtered to %d proteins with available structures (from %d total)",
            len(structurable_ids), len(all_ids),
        )

        work = Path(self.foldseek.work_dir)

        # --- Step 2: Build symlink dir for ALL structurable proteins ---
        all_dir = work / "all_structs"
        all_dir.mkdir(parents=True, exist_ok=True)
        for p in all_dir.iterdir():
            try:
                p.unlink()
            except Exception:
                pass

        structurable_ds = dataset.filter_by_protein_ids(structurable_ids, inplace=False)
        build_uid_structure_symlink_dir(
            structurable_ds,
            structures_dir,
            all_dir,
            suffix=self.query_suffix,
            prefer_exts=self._preferred_structure_exts(),
        )

        # --- Step 3: Foldseek all-vs-all → similarity pairs ---
        logger.info("[StructuralSimilaritySplit] Running all-vs-all Foldseek (%d proteins)...", len(structurable_ids))
        sim_pairs = _foldseek_all_vs_all(self.foldseek, all_dir, work, len(structurable_ids))

        # --- Step 4: Cluster at max_threshold (Union-Find) ---
        native_max_threshold = self.max_threshold * threshold_scale
        _, cluster2uids = cluster_union_find(
            structurable_ids, sim_pairs, native_max_threshold
        )
        clusters: List[List[str]] = list(cluster2uids.values())

        logger.info(
            "[StructuralSimilaritySplit] %d clusters from %d proteins at threshold %.2f",
            len(clusters), len(structurable_ids), self.max_threshold,
        )

        min_clusters = 1 + int(self.test_ratio > 0) + int(self.val_ratio > 0)
        if len(clusters) < min_clusters:
            raise ValueError(
                f"Not enough clusters to split: need at least {min_clusters}, got {len(clusters)} "
                f"from {len(structurable_ids)} proteins. Consider lowering max_threshold."
            )

        # --- Step 5: Cluster-level train / val / test split ---
        train_clusters, val_clusters, test_clusters = self.three_way_split_ids(
            clusters,
            self.test_ratio,
            self.val_ratio,
            self.seed,
        )

        train_ids = [u for c in train_clusters for u in c]
        val_ids   = [u for c in val_clusters   for u in c]
        test_ids  = [u for c in test_clusters  for u in c]

        self.train_dataset = dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset   = (
            dataset.filter_by_protein_ids(val_ids, inplace=False)
            if val_ids else ProteinDataset()
        )
        self.test_dataset  = dataset.filter_by_protein_ids(test_ids, inplace=False)
        reference_dataset = self.build_test_subset_reference_dataset(
            self.train_dataset,
            self.val_dataset,
        )

        (
            self.test_subsets,
            enforced_subsets,
            uid_to_min_threshold,
            max_similarity_to_reference,
            uid_to_difficulty_bucket,
        ) = self._build_test_subsets(
            reference_dataset,
            self.test_dataset,
            structures_dir=structures_dir,
            metric=metric,
            threshold_scale=threshold_scale,
        )
        self._annotate_test_metadata(
            enforced_subsets=enforced_subsets,
            uid_to_min_threshold=uid_to_min_threshold,
            max_similarity_to_reference=max_similarity_to_reference,
            uid_to_difficulty_bucket=uid_to_difficulty_bucket,
            reference_partitions=self.get_test_subset_reference_partitions(),
            metric=metric,
        )

        logger.info(
            "[StructuralSimilaritySplit] "
            "train=%d val=%d test=%d subset_reference=%s %s",
            len(self.train_dataset.records),
            len(self.val_dataset.records),
            len(self.test_dataset.records),
            ",".join(self.get_test_subset_reference_partitions()),
            " ".join(
                [
                    _format_test_subset_sizes(self.thresholds, self.test_subsets),
                    _format_named_subset_sizes(STRUCT_DIFFICULTY_SUBSET_NAMES, self.test_subsets),
                ]
            ),
        )

        return self._finalize_and_label()


# -----------------------------
# Temporal + similarity-stratified test subsets
# -----------------------------
# -----------------------------
class TemporalSimilarityStratifiedSplit(BaseSplitStrategy):
    split_type = SplitType.TEMPORAL_SIMILARITY_STRATIFIED
    _TEMPORAL_METADATA_PRIORITY: ClassVar[Tuple[SplitType, ...]] = (
        SplitType.THREE_WAY_TEMPORAL,
        SplitType.TEMPORAL,
        SplitType.TEMPORAL_SIMILARITY_STRATIFIED,
    )

    def __init__(
        self,
        val_ratio: float = 0.1,
        seed: int = 42,
        num_workers: int = 8,
        query_suffix: str = ".cif",
        omit_structurally_unknown: bool = False,
        # NEW: allow stable, Hydra-friendly work_dir control without injecting baseline objects
        work_dir: Optional[str] = None,
        # NEW: (optional) forward extra kwargs to baselines if you need later
        seq_aligner_kwargs: Optional[Dict[str, Any]] = None,
        foldseek_kwargs: Optional[Dict[str, Any]] = None,
    ):
        # this strategy uses temporal split, so test_ratio is irrelevant here
        super().__init__(test_ratio=0.0, val_ratio=val_ratio, seed=seed)

        self.temporal_split = TemporalSplit(
            test_ratio=0.0,
            val_ratio=val_ratio,
            seed=seed,
        )

        self.num_workers = int(num_workers)
        self.query_suffix = str(query_suffix)
        self.omit_structurally_unknown = bool(omit_structurally_unknown)

        self.work_dir = work_dir
        self.seq_aligner_kwargs = dict(seq_aligner_kwargs or {})
        self.foldseek_kwargs = dict(foldseek_kwargs or {})

        # Lazily constructed baselines (created at first split call)
        self._seq_aligner: Optional[AlignmentBasedBaseline] = None
        self._foldseek: Optional[FoldseekBaseline] = None

    @staticmethod
    def _build_similarity_reference_dataset(
        train_dataset: ProteinDataset,
        val_dataset: ProteinDataset,
    ) -> ProteinDataset:
        """
        Build the non-test reference set used to score temporal novelty subsets.

        Temporal NK difficulty should consider everything known before the test
        release, which means both train and validation partitions.
        """
        reference = ProteinDataset()
        reference.records = {
            **train_dataset.records,
            **val_dataset.records,
        }
        reference.metadata = {
            **train_dataset.metadata,
            **val_dataset.metadata,
        }
        return reference

    @classmethod
    def _find_temporal_metadata_namespace(
        cls,
        rec: ProteinRecord,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        meta = getattr(rec, "metadata", None) or {}
        splits = meta.get(SplitLabelPolicy.SPLITS_NAMESPACE_KEY, {})
        if not isinstance(splits, dict):
            return None, None

        for split_type in cls._TEMPORAL_METADATA_PRIORITY:
            namespace = splits.get(split_type.value)
            if isinstance(namespace, dict) and (
                "is_nk" in namespace or "is_lk" in namespace
            ):
                return split_type.value, namespace

        for namespace_name, namespace in splits.items():
            if isinstance(namespace, dict) and ("is_nk" in namespace or "is_lk" in namespace):
                return str(namespace_name), namespace

        return None, None

    @classmethod
    def _reuse_existing_temporal_partitions(
        cls,
        dataset: ProteinDataset,
    ) -> Tuple[ProteinDataset, ProteinDataset, ProteinDataset]:
        train_dataset = dataset.get_split("train")
        val_dataset = dataset.get_split("val")
        test_dataset = dataset.get_split("test")

        if not train_dataset.records:
            raise ValueError(
                "TemporalSimilarityStratifiedSplit requires --dataset-2 when the input dataset "
                "does not already expose a train partition."
            )
        if not test_dataset.records:
            raise ValueError(
                "TemporalSimilarityStratifiedSplit requires --dataset-2 when the input dataset "
                "does not already expose a test partition."
            )

        missing_temporal_labels = [
            uid
            for uid, rec in test_dataset.records.items()
            if cls._find_temporal_metadata_namespace(rec)[1] is None
        ]
        if missing_temporal_labels:
            preview = ",".join(missing_temporal_labels[:5])
            raise ValueError(
                "TemporalSimilarityStratifiedSplit requires existing temporal NK/LK metadata on the "
                f"input test partition. Missing metadata for {len(missing_temporal_labels)} test proteins "
                f"(examples: {preview})."
            )

        return train_dataset, val_dataset, test_dataset

    def _resolve_work_dir(self, context: Optional[SplitContext]) -> Path:
        """
        Choose a stable working directory without hard-coding paths inside strategies.

        Priority:
          1) explicit self.work_dir
          2) context.output_path (if your SplitContext carries it)
          3) current directory fallback
        """
        if self.work_dir:
            return Path(self.work_dir)

        # If your SplitContext has output_path, prefer it
        out = getattr(context, "output_path", None) if context is not None else None
        if out:
            return Path(out) / "work"

        return Path(".") / "work"

    def _ensure_baselines(self, context: Optional[SplitContext]) -> Tuple[MMSeqs2Baseline, FoldseekBaseline]:
        """
        Instantiate baselines internally (no injection).
        Cached on self for reuse.
        """
        work_root = self._resolve_work_dir(context)
        work_root.mkdir(parents=True, exist_ok=True)

        if self._seq_aligner is None:
            self._seq_aligner = MMSeqs2Baseline(
                work_dir=str(work_root / "seq_aligner"),
                **self.seq_aligner_kwargs,
            )

        if self._foldseek is None:
            foldseek_kwargs = dict(self.foldseek_kwargs)
            configured_metric = str(foldseek_kwargs.get("similarity_metric", "tm_score")).strip().lower()
            if configured_metric != "tm_score":
                logger.warning(
                    "[TemporalSimilarityStratifiedSplit] Overriding foldseek similarity_metric=%s "
                    "with tm_score because NK bucket thresholds are defined on TM-score.",
                    configured_metric,
                )
            foldseek_kwargs["similarity_metric"] = "tm_score"
            self._foldseek = FoldseekBaseline(
                work_dir=str(work_root / "foldseek"),
                **foldseek_kwargs,
            )

        return self._seq_aligner, self._foldseek

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        if context is None:
            raise ValueError("TemporalSimilarityStratifiedSplit requires context")
        if context.structures_dir is None:
            raise ValueError("TemporalSimilarityStratifiedSplit requires context.structures_dir")

        seq_aligner, foldseek = self._ensure_baselines(context)

        # 1) resolve train/val/test either from two release datasets or from an
        # already partitioned benchmark such as profuse-cafa5.
        if context.dataset_t1 is not None:
            temporal_ctx = SplitContext(dataset_t1=context.dataset_t1)
            temporal_res = self.temporal_split.split(dataset, temporal_ctx)
            self.train_dataset = temporal_res.train
            self.val_dataset = temporal_res.val
            self.test_dataset = temporal_res.test
            logger.info(
                "[TemporalSimilarityStratifiedSplit] Derived train/val/test from temporal releases "
                "train=%d val=%d test=%d",
                len(self.train_dataset.records),
                len(self.val_dataset.records),
                len(self.test_dataset.records),
            )
        else:
            (
                self.train_dataset,
                self.val_dataset,
                self.test_dataset,
            ) = self._reuse_existing_temporal_partitions(dataset)
            logger.info(
                "[TemporalSimilarityStratifiedSplit] Reusing existing split partitions "
                "train=%d val=%d test=%d",
                len(self.train_dataset.records),
                len(self.val_dataset.records),
                len(self.test_dataset.records),
            )

        reference_dataset = self._build_similarity_reference_dataset(
            self.train_dataset,
            self.val_dataset,
        )

        # 2) train sequence aligner on the full non-test reference set
        seq_aligner.train(reference_dataset)

        # 3) prep foldseek dirs and train on the full non-test reference set
        structures_dir = Path(context.structures_dir)

        work = Path(foldseek.work_dir)
        db_dir = work / "temporal_train_structs"
        q_dir = work / "temporal_query_structs"
        db_dir.mkdir(parents=True, exist_ok=True)
        q_dir.mkdir(parents=True, exist_ok=True)

        for d in (db_dir, q_dir):
            for p in d.iterdir():
                try:
                    p.unlink()
                except Exception:
                    pass

        reference_links = build_uid_structure_symlink_dir(
            reference_dataset,
            structures_dir,
            db_dir,
            suffix=self.query_suffix,
        )
        test_links = build_uid_structure_symlink_dir(
            self.test_dataset,
            structures_dir,
            q_dir,
            suffix=self.query_suffix,
        )

        usable_reference_ids = set(reference_links)
        usable_test_ids = set(test_links)
        missing_test_structure_ids = sorted(set(self.test_dataset.get_protein_ids()) - usable_test_ids)
        missing_test_structure_count = len(missing_test_structure_ids)

        if missing_test_structure_count:
            if self.omit_structurally_unknown:
                logger.info(
                    "[TemporalSimilarityStratifiedSplit] Omitting %d/%d test proteins without usable structures "
                    "before NK bucketing.",
                    missing_test_structure_count,
                    len(self.test_dataset.records),
                )
                self.test_dataset = self.test_dataset.filter_by_protein_ids(
                    sorted(usable_test_ids),
                    inplace=False,
                )
            else:
                logger.info(
                    "[TemporalSimilarityStratifiedSplit] Retaining %d/%d test proteins without usable structures. "
                    "They will keep struct_max_to_reference=0.0 and be flagged in metadata/manifest.",
                    missing_test_structure_count,
                    len(self.test_dataset.records),
                )

        if not usable_reference_ids:
            logger.warning(
                "[TemporalSimilarityStratifiedSplit] No reference proteins have usable structures. "
                "Structural novelty will default to tm_score=0.0 for all retained test proteins."
            )

        foldseek.db_input_dir = str(db_dir)
        foldseek.query_input_dir = str(q_dir)
        foldseek.structure_suffix = self.query_suffix
        foldseek.train(reference_dataset)

        logger.info(
            "[TemporalSimilarityStratifiedSplit] Using reference=%d (train=%d + val=%d) test=%d",
            len(reference_dataset.records),
            len(self.train_dataset.records),
            len(self.val_dataset.records),
            len(self.test_dataset.records),
        )

        # 4) compute max-to-reference similarities
        seq_max_raw = seq_aligner.max_similarity_to_train(
            self.test_dataset, metric="pident", num_workers=self.num_workers, default=0.0
        )
        seq_max = {
            uid: _normalize_similarity_score(score)
            for uid, score in seq_max_raw.items()
        }
        struct_max = foldseek.max_similarity_to_train(
            self.test_dataset, metric="tm_score", num_workers=self.num_workers, default=0.0
        )

        # 5) categorize
        buckets: Dict[str, List[str]] = {name: [] for name in TEMPORAL_NK_BUCKET_NAMES}

        for uid, rec in self.test_dataset.records.items():
            temporal_source, temporal_meta = self._find_temporal_metadata_namespace(rec)
            if temporal_meta is None:
                raise ValueError(
                    f"TemporalSimilarityStratifiedSplit could not find temporal NK/LK metadata for test protein {uid}."
                )
            is_nk = bool(temporal_meta.get("is_nk", False))
            is_lk = bool(temporal_meta.get("is_lk", False))
            has_usable_structure = uid in usable_test_ids

            seq = float(seq_max.get(uid, 0.0))
            st = float(struct_max.get(uid, 0.0))
            cat = _classify_temporal_similarity_bucket(
                is_nk=is_nk,
                is_lk=is_lk,
                seq_similarity=seq,
                tm_score=st,
            )

            # store under THIS split type namespace
            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["seq_max_to_reference"] = seq
            smeta["struct_max_to_reference"] = st
            smeta["reference_partitions"] = ["train", "val"]
            smeta["struct_metric"] = "tm_score"
            smeta["seq_remote_max"] = TEMPORAL_NK_SEQ_REMOTE_MAX
            smeta["seq_easy_min"] = TEMPORAL_NK_SEQ_EASY_MIN
            smeta["struct_remote_min"] = TEMPORAL_NK_STRUCT_REMOTE_MIN
            smeta["struct_easy_min"] = TEMPORAL_NK_STRUCT_EASY_MIN
            smeta["category"] = cat
            smeta["is_nk"] = is_nk
            smeta["is_lk"] = is_lk
            smeta["has_usable_structure"] = has_usable_structure
            smeta["struct_score_missing"] = not has_usable_structure
            smeta["source_temporal_split"] = temporal_source
            if "interval" in temporal_meta:
                smeta["source_interval"] = temporal_meta["interval"]

            buckets[cat].append(uid)

        # 6) create test_subsets
        self.test_subsets = {
            name: self.test_dataset.filter_by_protein_ids(ids, inplace=False) if ids else ProteinDataset()
            for name, ids in buckets.items()
        }

        logger.info(
            "[TemporalSimilarityStratifiedSplit] "
            f"train={len(self.train_dataset.records)} "
            f"val={len(self.val_dataset.records)} "
            f"test={len(self.test_dataset.records)} "
            f"missing_structure={missing_test_structure_count} "
            f"LK={len(self.test_subsets['LK'].records)} "
            f"NK_easy={len(self.test_subsets['NK_easy'].records)} "
            f"NK_remote={len(self.test_subsets['NK_remote'].records)} "
            f"NK_intermediate={len(self.test_subsets['NK_intermediate'].records)} "
            f"NK_hard={len(self.test_subsets['NK_hard'].records)}"
        )

        return self._finalize_and_label()


class SimilarityStratifiedSplit(BaseSplitStrategy):
    split_type = SplitType.SIMILARITY_STRATIFIED

    def __init__(
        self,
        test_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42,
        num_workers: int = 8,
        query_suffix: str = ".cif",
        work_dir: Optional[str] = None,
        test_subset_reference_partitions: str = "train,val",
        omit_structurally_unknown: bool = False,
        seq_aligner_kwargs: Optional[Dict[str, Any]] = None,
        foldseek_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
        self.num_workers = int(num_workers)
        self.query_suffix = str(query_suffix)
        self.work_dir = work_dir
        self.omit_structurally_unknown = bool(omit_structurally_unknown)
        self.test_subset_reference_partitions = _normalize_test_subset_reference_partitions(
            test_subset_reference_partitions
        )

        self.seq_aligner_kwargs = dict(seq_aligner_kwargs or {})
        self.foldseek_kwargs = dict(foldseek_kwargs or {})

        self._seq_aligner: Optional[AlignmentBasedBaseline] = None
        self._foldseek: Optional[FoldseekBaseline] = None

    def get_test_subset_reference_partitions(self) -> Tuple[str, ...]:
        return self.test_subset_reference_partitions

    def build_test_subset_reference_dataset(
        self,
        train_dataset: ProteinDataset,
        val_dataset: ProteinDataset,
    ) -> ProteinDataset:
        return _combine_named_datasets(
            {"train": train_dataset, "val": val_dataset},
            self.test_subset_reference_partitions,
        )

    def _resolve_work_dir(self, context: Optional[SplitContext]) -> Path:
        if self.work_dir:
            return Path(self.work_dir)

        out = getattr(context, "output_path", None) if context is not None else None
        if out:
            return Path(out) / "work"

        return Path(".") / "work"

    def _ensure_baselines(
        self,
        context: Optional[SplitContext],
    ) -> Tuple[MMSeqs2Baseline, FoldseekBaseline]:
        work_root = self._resolve_work_dir(context)
        work_root.mkdir(parents=True, exist_ok=True)

        if self._seq_aligner is None:
            self._seq_aligner = MMSeqs2Baseline(
                work_dir=str(work_root / "seq_aligner"),
                **self.seq_aligner_kwargs,
            )

        if self._foldseek is None:
            foldseek_kwargs = dict(self.foldseek_kwargs)
            configured_metric = str(foldseek_kwargs.get("similarity_metric", "tm_score")).strip().lower()
            if configured_metric != "tm_score":
                logger.warning(
                    "[SimilarityStratifiedSplit] Overriding foldseek similarity_metric=%s "
                    "with tm_score because combined similarity buckets are defined on TM-score.",
                    configured_metric,
                )
            foldseek_kwargs["similarity_metric"] = "tm_score"
            self._foldseek = FoldseekBaseline(
                work_dir=str(work_root / "foldseek"),
                **foldseek_kwargs,
            )

        return self._seq_aligner, self._foldseek

    def split(self, dataset: ProteinDataset, context: Optional[SplitContext] = None) -> SplitResult:
        if context is None or context.structures_dir is None:
            raise ValueError("SimilarityStratifiedSplit requires context.structures_dir")

        seq_aligner, foldseek = self._ensure_baselines(context)

        all_ids = dataset.get_protein_ids()
        train_ids, val_ids, test_ids = self.three_way_split_ids(
            all_ids,
            self.test_ratio,
            self.val_ratio,
            self.seed,
        )

        self.train_dataset = dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset = dataset.filter_by_protein_ids(val_ids, inplace=False) if val_ids else ProteinDataset()
        self.test_dataset = dataset.filter_by_protein_ids(test_ids, inplace=False) if test_ids else ProteinDataset()

        reference_dataset = self.build_test_subset_reference_dataset(
            self.train_dataset,
            self.val_dataset,
        )

        seq_aligner.train(reference_dataset)
        seq_max_raw = seq_aligner.max_similarity_to_train(
            self.test_dataset,
            metric="pident",
            num_workers=self.num_workers,
            default=0.0,
        )
        seq_max = {
            uid: _normalize_similarity_score(score)
            for uid, score in seq_max_raw.items()
        }

        structures_dir = Path(context.structures_dir)
        work = Path(foldseek.work_dir)
        db_dir = work / "reference_structs"
        q_dir = work / "query_structs"
        db_dir.mkdir(parents=True, exist_ok=True)
        q_dir.mkdir(parents=True, exist_ok=True)

        for directory in (db_dir, q_dir):
            for path in directory.iterdir():
                try:
                    path.unlink()
                except Exception:
                    pass

        reference_links = build_uid_structure_symlink_dir(
            reference_dataset,
            structures_dir,
            db_dir,
            suffix=self.query_suffix,
        )
        test_links = build_uid_structure_symlink_dir(
            self.test_dataset,
            structures_dir,
            q_dir,
            suffix=self.query_suffix,
        )

        usable_reference_ids = set(reference_links)
        usable_test_ids = set(test_links)
        missing_test_structure_ids = sorted(set(self.test_dataset.get_protein_ids()) - usable_test_ids)
        missing_test_structure_count = len(missing_test_structure_ids)

        if missing_test_structure_count:
            if self.omit_structurally_unknown:
                logger.info(
                    "[SimilarityStratifiedSplit] Omitting %d/%d test proteins without usable structures "
                    "before combined similarity bucketing.",
                    missing_test_structure_count,
                    len(self.test_dataset.records),
                )
                self.test_dataset = self.test_dataset.filter_by_protein_ids(
                    sorted(usable_test_ids),
                    inplace=False,
                )
                seq_max = {
                    uid: score
                    for uid, score in seq_max.items()
                    if uid in usable_test_ids
                }
            else:
                logger.info(
                    "[SimilarityStratifiedSplit] Retaining %d/%d test proteins without usable structures. "
                    "They will keep struct_max_to_reference=0.0 and be flagged in metadata/manifest.",
                    missing_test_structure_count,
                    len(self.test_dataset.records),
                )

        foldseek.db_input_dir = str(db_dir)
        foldseek.query_input_dir = str(q_dir)
        foldseek.structure_suffix = self.query_suffix

        if usable_reference_ids:
            foldseek.train(reference_dataset)
            struct_max = foldseek.max_similarity_to_train(
                self.test_dataset,
                metric="tm_score",
                num_workers=self.num_workers,
                default=0.0,
            )
        else:
            logger.warning(
                "[SimilarityStratifiedSplit] No reference proteins have usable structures. "
                "Structural novelty will default to tm_score=0.0 for all retained test proteins."
            )
            struct_max = {uid: 0.0 for uid in self.test_dataset.get_protein_ids()}

        combined_buckets: Dict[str, List[str]] = {name: [] for name in SIMILARITY_BUCKET_NAMES}
        seq_difficulty_members, uid_to_seq_difficulty_bucket = _build_difficulty_bucket_members(
            seq_max,
            prefix="seq",
        )
        struct_difficulty_members, uid_to_struct_difficulty_bucket = _build_difficulty_bucket_members(
            {
                uid: float(struct_max.get(uid, 0.0))
                for uid in self.test_dataset.get_protein_ids()
            },
            prefix="struct",
        )
        reference_partitions = self.get_test_subset_reference_partitions()

        for uid, rec in self.test_dataset.records.items():
            seq = float(seq_max.get(uid, 0.0))
            st = float(struct_max.get(uid, 0.0))
            bucket = _classify_similarity_bucket(
                seq_similarity=seq,
                tm_score=st,
            )

            smeta = SplitLabelPolicy.get_split_namespace(rec, self.split_type)
            smeta["seq_max_to_reference"] = seq
            smeta["struct_max_to_reference"] = st
            smeta["difficulty_bucket"] = bucket
            smeta["seq_difficulty_bucket"] = uid_to_seq_difficulty_bucket.get(uid)
            smeta["struct_difficulty_bucket"] = uid_to_struct_difficulty_bucket.get(uid)
            smeta["reference_partitions"] = list(reference_partitions)
            smeta["struct_metric"] = "tm_score"
            smeta["seq_remote_max"] = TEMPORAL_NK_SEQ_REMOTE_MAX
            smeta["seq_easy_min"] = TEMPORAL_NK_SEQ_EASY_MIN
            smeta["struct_remote_min"] = TEMPORAL_NK_STRUCT_REMOTE_MIN
            smeta["struct_easy_min"] = TEMPORAL_NK_STRUCT_EASY_MIN
            smeta["missing_structure"] = uid not in usable_test_ids
            if reference_partitions == ("train",):
                smeta["seq_max_to_train"] = seq
                smeta["struct_max_to_train"] = st
            else:
                smeta.pop("seq_max_to_train", None)
                smeta.pop("struct_max_to_train", None)

            combined_buckets[bucket].append(uid)

        self.test_subsets = {}
        for subset_name, subset_ids in {
            **{name: sorted(ids) for name, ids in seq_difficulty_members.items()},
            **{name: sorted(ids) for name, ids in struct_difficulty_members.items()},
            **{name: sorted(ids) for name, ids in combined_buckets.items()},
        }.items():
            self.test_subsets[subset_name] = (
                self.test_dataset.filter_by_protein_ids(subset_ids, inplace=False)
                if subset_ids else ProteinDataset()
            )

        logger.info(
            "[SimilarityStratifiedSplit] "
            f"train={len(self.train_dataset.records)} "
            f"val={len(self.val_dataset.records)} "
            f"test={len(self.test_dataset.records)} "
            f"missing_structure={missing_test_structure_count} "
            f"{_format_named_subset_sizes(SEQ_DIFFICULTY_SUBSET_NAMES, self.test_subsets)} "
            f"{_format_named_subset_sizes(STRUCT_DIFFICULTY_SUBSET_NAMES, self.test_subsets)} "
            f"easy={len(self.test_subsets['easy'].records)} "
            f"remote={len(self.test_subsets['remote'].records)} "
            f"intermediate={len(self.test_subsets['intermediate'].records)} "
            f"hard={len(self.test_subsets['hard'].records)}"
        )

        return self._finalize_and_label()



# -----------------------------
# Saving artifacts (IO belongs outside strategies)
# -----------------------------
class SplitArtifactWriter:
    @staticmethod
    def _manifest_column_name(split_type: SplitType, subset_name: str) -> str:
        match = re.fullmatch(r"lt_(\d+)", subset_name)
        if match:
            suffix = match.group(1)
            if split_type == SplitType.SEQUENCE_SIMILARITY:
                return f"seq_{suffix}"
            if split_type == SplitType.STRUCTURAL_SIMILARITY:
                return f"struct_{suffix}"
        return subset_name

    @staticmethod
    def _subset_sort_key(item: Tuple[str, str]) -> Tuple[int, str, int]:
        subset_name, column_name = item
        match = re.fullmatch(r"(?:lt|seq|struct)_(\d+)", subset_name) or re.fullmatch(
            r"(?:lt|seq|struct)_(\d+)",
            column_name,
        )
        if match:
            return (0, column_name.split("_", 1)[0], int(match.group(1)))
        difficulty_match = re.fullmatch(r"(seq|struct)_(hard|medium|easy)", subset_name) or re.fullmatch(
            r"(seq|struct)_(hard|medium|easy)",
            column_name,
        )
        if difficulty_match:
            prefix, bucket = difficulty_match.groups()
            return (1, prefix, DIFFICULTY_BUCKET_ORDER[bucket])
        bucket_name = (
            subset_name if subset_name in SIMILARITY_BUCKET_ORDER
            else column_name if column_name in SIMILARITY_BUCKET_ORDER
            else None
        )
        if bucket_name is not None:
            return (2, "similarity", SIMILARITY_BUCKET_ORDER[bucket_name])
        return (3, column_name, 0)

    @staticmethod
    def save_part(ds: ProteinDataset, outdir: Path, name: str, opts: SplitSaveOptions) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "[SplitArtifactWriter] Saving part name=%s proteins=%d ids=%s annotations=%s "
            "sequences=%s outdir=%s",
            name,
            len(ds.records),
            opts.protein_ids,
            opts.annotations,
            opts.sequences,
            outdir,
        )

        if opts.protein_ids:
            ds.save_protein_ids(outdir / f"{name}.txt")

        if opts.annotations:
            if opts.annotation_format == "json":
                ds.save(outdir / f"{name}_annotations.json")
            elif opts.annotation_format == "cafa5":
                write_cafa5(ds, str(outdir / f"{name}_annotations.tsv"))
            elif opts.annotation_format == "pdbch":
                write_pdbch(ds, str(outdir / f"{name}_annotations.tsv"))
            else:
                raise ValueError(f"Unsupported annotation format: {opts.annotation_format}")

        if opts.sequences:
            ds.save_sequences_as_fasta(outdir / f"{name}_sequences.fasta")

    @classmethod
    def build_test_subset_manifest(cls, result: SplitResult) -> pd.DataFrame:
        column_pairs = [
            (subset_name, cls._manifest_column_name(result.split_type, subset_name))
            for subset_name in (result.test_subsets or {})
        ]
        seen_columns: Set[str] = set()
        for _, column_name in column_pairs:
            if column_name in seen_columns:
                raise ValueError(f"Duplicate test subset manifest column: {column_name}")
            seen_columns.add(column_name)

        ordered_pairs = sorted(column_pairs, key=cls._subset_sort_key)
        subset_members = {
            subset_name: set(subset_ds.get_protein_ids())
            for subset_name, subset_ds in (result.test_subsets or {}).items()
        }
        columns = ["uid"]
        include_temporal_structure_flags = result.split_type == SplitType.TEMPORAL_SIMILARITY_STRATIFIED
        include_similarity_missing_structure = result.split_type == SplitType.SIMILARITY_STRATIFIED
        if include_temporal_structure_flags:
            columns.extend(["has_usable_structure", "struct_score_missing"])
        if include_similarity_missing_structure:
            columns.append("missing_structure")
        columns.extend([column_name for _, column_name in ordered_pairs])
        rows: List[Dict[str, Any]] = []

        for uid in result.test.get_protein_ids():
            row: Dict[str, Any] = {"uid": uid}
            if include_temporal_structure_flags:
                smeta = result.test.records[uid].metadata.get("splits", {}).get(
                    SplitType.TEMPORAL_SIMILARITY_STRATIFIED.value,
                    {},
                )
                row["has_usable_structure"] = bool(smeta.get("has_usable_structure", False))
                row["struct_score_missing"] = bool(smeta.get("struct_score_missing", False))
            if include_similarity_missing_structure:
                smeta = result.test.records[uid].metadata.get("splits", {}).get(
                    SplitType.SIMILARITY_STRATIFIED.value,
                    {},
                )
                row["missing_structure"] = bool(smeta.get("missing_structure", False))
            for subset_name, column_name in ordered_pairs:
                row[column_name] = uid in subset_members[subset_name]
            rows.append(row)

        return pd.DataFrame(rows, columns=columns)

    @classmethod
    def save_test_subset_manifest(cls, result: SplitResult, opts: SplitSaveOptions) -> None:
        manifest = cls.build_test_subset_manifest(result)
        output_path = Path(opts.output_path) / opts.test_subset_manifest_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(output_path, index=False)
        logger.info(
            "[SplitArtifactWriter] Saved test subset manifest rows=%d columns=%s path=%s",
            len(manifest),
            ",".join(manifest.columns),
            output_path,
        )

    @classmethod
    def save(cls, result: SplitResult, opts: SplitSaveOptions) -> None:
        outdir = Path(opts.output_path)
        outdir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "[SplitArtifactWriter] Saving split_type=%s to %s train=%d val=%d test=%d subsets=%d",
            result.split_type.value,
            outdir,
            len(result.train.records),
            len(result.val.records),
            len(result.test.records),
            len(result.test_subsets or {}),
        )

        cls.save_part(result.train, outdir, "train", opts)
        cls.save_part(result.val, outdir, "val", opts)
        cls.save_part(result.test, outdir, "test", opts)

        for subset_name, subset_ds in (result.test_subsets or {}).items():
            cls.save_part(subset_ds, outdir, f"test_{subset_name}", opts)

        if opts.save_test_subset_manifest and result.test_subsets:
            cls.save_test_subset_manifest(result, opts)
        elif opts.save_test_subset_manifest:
            logger.info("[SplitArtifactWriter] Skipping test subset manifest because no test subsets were produced")

from profuse.data.dataset import ProteinDataset, OntologyAspect
from profuse.data.benchmarks.registry import benchmark_registry
from profuse.data.dataset_manager import ProteinDatasetManager  # adjust to your actual module
from profuse.data.utils import get_data_root


DatasetFormat = Literal[
    "cafa3", "cafa4", "cafa5", "cafa6",
    "pdbch", "blast_knn",
    "json", "parquet",
    "profuse-cafa5",
]


def _looks_like_dataset_path(ref: str) -> bool:
    return (
        "/" in ref
        or ref.startswith(".")
        or ref.startswith("~")
        or ref.endswith(".json")
        or ref.endswith(".parquet")
        or ref.endswith(".h5")
        or ref.endswith(".hdf5")
        or ref.endswith(".lmdb")
    )


def _load_dataset_with_manager(
    src: str | Path,
    *,
    aspect: Optional[OntologyAspect] = None,
    go_obo_path: Optional[str | Path] = None,
    support_threshold: Optional[int] = None,
    transform_labels: bool = False,
    download_if_missing: bool = True,
    fmt: Optional[DatasetFormat] = None,
) -> ProteinDataset:
    dataset_name: Optional[str] = None
    resolved_source: Path
    resolved_kind: str
    should_download = False

    if isinstance(src, Path):
        resolved_source = src.expanduser()
        resolved_kind = "filesystem_path"
    else:
        raw_ref = str(src)
        expanded = Path(raw_ref).expanduser()
        if benchmark_registry.has(raw_ref):
            dataset_name = raw_ref
            resolved_source = get_data_root() / "benchmarks" / raw_ref
            resolved_kind = "registered_benchmark"
            should_download = download_if_missing
        elif expanded.exists() or _looks_like_dataset_path(raw_ref):
            resolved_source = expanded
            resolved_kind = "filesystem_path"
        else:
            dataset_name = raw_ref
            resolved_source = get_data_root() / "benchmarks" / raw_ref
            resolved_kind = "benchmark_directory_alias"

    logger.info(
        "[_load_dataset_with_manager] Loading kind=%s source=%s dataset_name=%s fmt=%s "
        "support_threshold=%s download_if_missing=%s",
        resolved_kind,
        resolved_source,
        dataset_name,
        fmt,
        support_threshold,
        should_download,
    )
    mgr = ProteinDatasetManager(
        source=resolved_source,
        dataset_name=dataset_name,
        format=fmt,
        aspect=aspect,
        go_obo_path=Path(go_obo_path) if go_obo_path else None,
        support_threshold=support_threshold,
        transform_labels=transform_labels,
        download_if_missing=should_download,
    )
    mgr.ensure_ready()
    logger.info(
        "[_load_dataset_with_manager] Loaded source=%s dataset_name=%s proteins=%d",
        resolved_source,
        dataset_name,
        len(mgr.dataset.records),
    )
    return mgr.dataset


def load_dataset_any(
    src: str | Path,
    *,
    aspect: Optional[OntologyAspect] = None,
    go_obo_path: Optional[str | Path] = None,
    support_threshold: Optional[int] = None,
    transform_labels: bool = False,
    prepared: bool = False,  # kept for API compatibility
    download_if_missing: bool = True,
    fmt: Optional[DatasetFormat] = None,
) -> ProteinDataset:
    # If src is a registered benchmark key, use manager
    if isinstance(src, str) and benchmark_registry.has(src):
        logger.info(
            "[load_dataset_any] Loading benchmark dataset key=%s fmt=%s aspect=%s "
            "support_threshold=%s download_if_missing=%s",
            src,
            fmt,
            aspect,
            support_threshold,
            download_if_missing,
        )
        mgr = ProteinDatasetManager(
            dataset_name=src,
            format=fmt,  # optional override; usually None
            aspect=aspect,
            go_obo_path=Path(go_obo_path) if go_obo_path else None,
            support_threshold=support_threshold,
            transform_labels=transform_labels,
            download_if_missing=download_if_missing,
        )
        mgr.ensure_ready()
        logger.info(
            "[load_dataset_any] Loaded benchmark dataset key=%s proteins=%d",
            src,
            len(mgr.dataset.records),
        )
        return mgr.dataset

    # Otherwise treat as filesystem path
    p = Path(src)

    if p.is_file():
        logger.info("[load_dataset_any] Loading dataset file=%s", p)
        if p.suffix == ".parquet":
            dataset = ProteinDataset.load_parquet(p)
            logger.info(
                "[load_dataset_any] Loaded parquet dataset file=%s proteins=%d",
                p,
                len(dataset.records),
            )
            return dataset
        if p.suffix == ".json":
            ds = ProteinDataset()
            ds.load(str(p), format="json")
            logger.info(
                "[load_dataset_any] Loaded json dataset file=%s proteins=%d",
                p,
                len(ds.records),
            )
            return ds
        raise ValueError(f"Unsupported dataset file: {p}")

    if p.is_dir():
        logger.info("[load_dataset_any] Loading dataset directory=%s", p)
        # prefer dataset.json
        dj = p / "dataset.json"
        if dj.exists():
            ds = ProteinDataset()
            ds.load(str(dj), format="json")
            logger.info(
                "[load_dataset_any] Loaded dataset.json directory=%s proteins=%d",
                p,
                len(ds.records),
            )
            return ds
        # fallback to split layout under this directory
        mgr = ProteinDatasetManager(
            source=p,
            format="split_proteins",
            aspect=aspect,
            go_obo_path=Path(go_obo_path) if go_obo_path else None,
            support_threshold=support_threshold,
            transform_labels=transform_labels,
            download_if_missing=False,
        )
        mgr.ensure_ready()
        logger.info(
            "[load_dataset_any] Loaded split directory=%s proteins=%d",
            p,
            len(mgr.dataset.records),
        )
        return mgr.dataset

    raise FileNotFoundError(f"Dataset not found: {p}")



# -----------------------------
# CLI / Hydra-friendly runner
# -----------------------------
@dataclass
class RunnerConfig:
    dataset: str                    # can be path OR dataset key
    output_path: str
    dataset_t1: Optional[str] = None
    dataset_t2: Optional[str] = None
    dataset_similarity: Optional[str] = None
    dataset_partition: Optional[str] = None
    dataset_similarity_partition: Optional[str] = None
    preserve_test: bool = False
    structures_dir: Optional[str] = None

    # manager options (optional)
    go_obo_path: Optional[str] = None
    support_threshold: Optional[int] = None

    # save opts
    protein_ids: bool = True
    annotations: bool = False
    sequences: bool = False
    annotation_format: Literal["json", "cafa5", "pdbch"] = "json"
    save_test_subset_manifest: bool = True
    test_subset_manifest_name: str = "test.csv"

def _select_partition(
    dataset: ProteinDataset,
    partition: Optional[str],
    *,
    role: str,
) -> ProteinDataset:
    partitions = _parse_partition_spec(partition, role=role)
    if not partitions:
        return dataset

    logger.info(
        "[run_split_from_paths] Selecting %s partition(s)=%s from %d proteins",
        role,
        ",".join(partitions),
        len(dataset.records),
    )
    if len(partitions) == 1:
        selected = dataset.get_split(partitions[0])
        if not selected.records:
            raise ValueError(
                f"Requested {role} partition '{partitions[0]}', but the loaded dataset "
                "does not expose any records for that split."
            )
    else:
        selected_ids: List[str] = []
        seen_ids: Set[str] = set()
        for part in partitions:
            partition_dataset = dataset.get_split(part)
            if not partition_dataset.records:
                raise ValueError(
                    f"Requested {role} partition '{part}', but the loaded dataset "
                    "does not expose any records for that split."
                )
            for uid in partition_dataset.get_protein_ids():
                if uid not in seen_ids:
                    selected_ids.append(uid)
                    seen_ids.add(uid)
        selected = dataset.filter_by_protein_ids(selected_ids, inplace=False)
    logger.info(
        "[run_split_from_paths] Selected %s partition(s)=%s proteins=%d",
        role,
        ",".join(partitions),
        len(selected.records),
    )
    return selected

def run_split_from_paths(strategy: BaseSplitStrategy, cfg: RunnerConfig) -> SplitResult:
    logger.info(
        "[run_split_from_paths] Starting strategy=%s dataset=%s dataset_partition=%s "
        "preserve_test=%s dataset_similarity=%s dataset_similarity_partition=%s dataset_t1=%s dataset_t2=%s "
        "structures_dir=%s output=%s",
        strategy.__class__.__name__,
        cfg.dataset,
        cfg.dataset_partition,
        cfg.preserve_test,
        cfg.dataset_similarity,
        cfg.dataset_similarity_partition,
        cfg.dataset_t1,
        cfg.dataset_t2,
        cfg.structures_dir,
        cfg.output_path,
    )
    if cfg.preserve_test and cfg.dataset_partition != "train":
        raise ValueError("preserve_test requires dataset_partition='train'.")
    if cfg.preserve_test and (
        cfg.dataset_similarity is not None or cfg.dataset_similarity_partition is not None
    ):
        raise ValueError(
            "preserve_test cannot be combined with dataset_similarity or "
            "dataset_similarity_partition. The preserved test split is automatically "
            "subsetted against the generated train split."
        )

    ds0 = _load_dataset_with_manager(
        cfg.dataset,
        go_obo_path=cfg.go_obo_path,
        support_threshold=cfg.support_threshold,
        transform_labels=False,
    )
    ds0 = _select_partition(ds0, cfg.dataset_partition, role="dataset")
    logger.info(
        "[run_split_from_paths] Primary dataset ready proteins=%d",
        len(ds0.records),
    )

    ctx = SplitContext()
    if cfg.dataset_t1:
        ctx.dataset_t1 = _load_dataset_with_manager(
            cfg.dataset_t1,
            go_obo_path=cfg.go_obo_path,
            support_threshold=cfg.support_threshold,
            transform_labels=False,
        )
        logger.info(
            "[run_split_from_paths] Loaded dataset_t1 proteins=%d",
            _dataset_size(ctx.dataset_t1),
        )
    if cfg.dataset_t2:
        ctx.dataset_t2 = _load_dataset_with_manager(
            cfg.dataset_t2,
            go_obo_path=cfg.go_obo_path,
            support_threshold=cfg.support_threshold,
            transform_labels=False,
        )
        logger.info(
            "[run_split_from_paths] Loaded dataset_t2 proteins=%d",
            _dataset_size(ctx.dataset_t2),
        )
    if cfg.dataset_similarity:
        ctx.similarity_dataset = _load_dataset_with_manager(
            cfg.dataset_similarity,
            go_obo_path=cfg.go_obo_path,
            support_threshold=cfg.support_threshold,
            transform_labels=False,
        )
        ctx.similarity_partitions = (
            tuple(_parse_partition_spec(cfg.dataset_similarity_partition, role="similarity_dataset"))
            if cfg.dataset_similarity_partition
            else ("train",)
        )
    elif cfg.dataset_similarity_partition:
        logger.info(
            "[run_split_from_paths] Reusing primary dataset source=%s to load similarity partition=%s",
            cfg.dataset,
            cfg.dataset_similarity_partition,
        )
        ctx.similarity_dataset = _load_dataset_with_manager(
            cfg.dataset,
            go_obo_path=cfg.go_obo_path,
            support_threshold=cfg.support_threshold,
            transform_labels=False,
        )
        ctx.similarity_partitions = tuple(
            _parse_partition_spec(
                cfg.dataset_similarity_partition,
                role="similarity_dataset",
            )
        )

    if ctx.similarity_dataset is not None:
        ctx.similarity_dataset = _select_partition(
            ctx.similarity_dataset,
            cfg.dataset_similarity_partition,
            role="similarity_dataset",
        )
        logger.info(
            "[run_split_from_paths] Similarity dataset ready proteins=%d",
            _dataset_size(ctx.similarity_dataset),
        )
    if cfg.structures_dir:
        ctx.structures_dir = Path(cfg.structures_dir)
        logger.info("[run_split_from_paths] Using structures_dir=%s", ctx.structures_dir)

    result = strategy.split(ds0, ctx)
    if cfg.preserve_test:
        if result.test.records:
            raise ValueError(
                "preserve_test requires the split strategy to leave the generated test split empty. "
                "Use RandomSplit(test_ratio=0.0) or the create-split --preserve-test option."
            )
        preserved_test = _load_dataset_with_manager(
            cfg.dataset,
            go_obo_path=cfg.go_obo_path,
            support_threshold=cfg.support_threshold,
            transform_labels=False,
        )
        preserved_test = _select_partition(preserved_test, "test", role="preserved_test")
        preserved_test_subsets = result.test_subsets
        if isinstance(strategy, (SequenceSimilaritySplit, StructuralSimilaritySplit)):
            similarity_reference = strategy.build_test_subset_reference_dataset(
                result.train,
                result.val,
            )
            subset_ctx = SplitContext(
                similarity_dataset=similarity_reference,
                similarity_partitions=strategy.get_test_subset_reference_partitions(),
                structures_dir=ctx.structures_dir,
            )
            subset_result = strategy.split(preserved_test, subset_ctx)
            preserved_test = subset_result.test
            preserved_test_subsets = subset_result.test_subsets
            logger.info(
                "[run_split_from_paths] Rebuilt preserved test subsets against generated reference=%s "
                "proteins=%d subsets=%d",
                ",".join(strategy.get_test_subset_reference_partitions()),
                len(preserved_test.records),
                len(preserved_test_subsets),
            )
        else:
            SplitLabelPolicy.mark_dataset(preserved_test, result.split_type, "test")
        result = SplitResult(
            train=result.train,
            val=result.val,
            test=preserved_test,
            test_subsets=preserved_test_subsets,
            split_type=result.split_type,
        )
        logger.info(
            "[run_split_from_paths] Preserved existing test partition proteins=%d",
            len(result.test.records),
        )
    logger.info(
        "[run_split_from_paths] Split complete split_type=%s train=%d val=%d test=%d subsets=%d",
        result.split_type.value,
        len(result.train.records),
        len(result.val.records),
        len(result.test.records),
        len(result.test_subsets),
    )

    save_opts = SplitSaveOptions(
        output_path=Path(cfg.output_path),
        protein_ids=cfg.protein_ids,
        annotations=cfg.annotations,
        sequences=cfg.sequences,
        annotation_format=cfg.annotation_format,
        save_test_subset_manifest=cfg.save_test_subset_manifest,
        test_subset_manifest_name=cfg.test_subset_manifest_name,
    )
    SplitArtifactWriter.save(result, save_opts)
    logger.info("[run_split_from_paths] Finished output=%s", cfg.output_path)
    return result



# -----------------------------
# Optional: Manager adapter
# -----------------------------
class SplitManagerAdapter:
    """
    If your ProteinDatasetManager can supply already-loaded datasets, use this.
    No IO here.

    The manager contract you described:
      - manager.get_dataset(name_or_key) -> ProteinDataset
      - manager.get_split_records() reads rec.metadata["split"]
    """

    def __init__(self, manager: Any):
        self.manager = manager

    def run(
        self,
        strategy: BaseSplitStrategy,
        dataset_key_t0: str,
        dataset_key_t1: Optional[str] = None,
        dataset_key_t2: Optional[str] = None,
        structures_dir: Optional[str | Path] = None,
    ) -> SplitResult:
        ds0 = self.manager.get_dataset(dataset_key_t0)

        ctx = SplitContext()
        if dataset_key_t1 is not None:
            ctx.dataset_t1 = self.manager.get_dataset(dataset_key_t1)
        if dataset_key_t2 is not None:
            ctx.dataset_t2 = self.manager.get_dataset(dataset_key_t2)
        if structures_dir is not None:
            ctx.structures_dir = Path(structures_dir)

        return strategy.split(ds0, ctx)


# -----------------------------
# Example Hydra entrypoint (optional)
# -----------------------------


# conf/split.yaml

import hydra
from omegaconf import DictConfig
from hydra.utils import instantiate

@hydra.main(version_base=None, config_path="../conf", config_name="split")
def main(cfg: DictConfig):
    strategy = instantiate(cfg.strategy)
    runner_cfg = RunnerConfig(
        dataset_path=cfg.dataset_path,
        dataset_path_t1=cfg.get("dataset_path_t1"),
        dataset_path_t2=cfg.get("dataset_path_t2"),
        structures_dir=cfg.get("structures_dir"),
        output_path=cfg.output_path,
        protein_ids=cfg.protein_ids,
        annotations=cfg.annotations,
        sequences=cfg.sequences,
        annotation_format=cfg.annotation_format,
    )
    run_split_from_paths(strategy, runner_cfg)

if __name__ == "__main__":
    main()
