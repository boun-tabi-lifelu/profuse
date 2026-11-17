"""Runtime split helpers for training and baseline entrypoints.

This module enables optional on-the-fly split creation from Hydra configs.
It resolves dataset references, builds a split strategy, executes the split,
and saves train/val/test plus test subset artifacts to disk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from omegaconf import DictConfig, ListConfig

from profuse.data.split import (
    BaseSplitStrategy,
    RandomSplit,
    RunnerConfig,
    SimilarityStratifiedSplit,
    SequenceSimilaritySplit,
    SpeciesSplit,
    StructuralSimilaritySplit,
    TemporalSimilarityStratifiedSplit,
    TemporalSplit,
    ThreeWayTemporalSplit,
    run_split_from_paths,
)
from profuse.data.utils import get_data_root
from profuse.models.baselines.foldseek import FoldseekBaseline

logger = logging.getLogger(__name__)


def _split_enabled(split_cfg: Optional[DictConfig]) -> bool:
    if split_cfg is None:
        return False
    return bool(split_cfg.get("enabled", False))


def _looks_like_path(value: str) -> bool:
    return (
        "/" in value
        or value.startswith(".")
        or value.startswith("~")
        or value.endswith(".json")
        or value.endswith(".parquet")
    )


def _resolve_dataset_ref(ref: Optional[str], *, fallback_name: Optional[str] = None) -> Optional[str]:
    if ref:
        expanded = Path(ref).expanduser()
        if expanded.exists() or _looks_like_path(ref):
            return str(expanded)
        return str(get_data_root() / "benchmarks" / ref)

    if fallback_name:
        return str(get_data_root() / "benchmarks" / fallback_name)
    return None


def _parse_thresholds(raw_value, default: list[float]) -> list[float]:
    if raw_value is None:
        return list(default)

    if isinstance(raw_value, str):
        values = [v.strip() for v in raw_value.split(",") if v.strip()]
        if not values:
            return list(default)
        return [float(v) for v in values]

    if isinstance(raw_value, (list, tuple, ListConfig)):
        values = [float(v) for v in raw_value]
        if not values:
            return list(default)
        return values

    return [float(raw_value)]


def _normalize_split_type(split_type: str) -> str:
    key = split_type.strip().lower().replace("-", "_")
    aliases = {
        "temporal_3way": "three_way_temporal",
        "threeway_temporal": "three_way_temporal",
        "three_way": "three_way_temporal",
        "temporal_three_way": "three_way_temporal",
    }
    return aliases.get(key, key)


def _default_test_subset_reference_partitions(split_type: str) -> str:
    return "train,val" if split_type == "similarity_stratified" else "train"


def _build_split_strategy(split_cfg: DictConfig, output_dir: Path) -> BaseSplitStrategy:
    split_type = _normalize_split_type(str(split_cfg.get("type", "random")))
    strategy_name = str(split_cfg.get("strategy", "")).strip().lower().replace("-", "_")
    test_ratio = float(split_cfg.get("test_ratio", 0.1))
    val_ratio = float(split_cfg.get("val_ratio", 0.1))
    seed = int(split_cfg.get("seed", 42))
    raw_test_subset_reference_partitions = split_cfg.get("test_subset_reference_partitions")
    if raw_test_subset_reference_partitions is None or str(raw_test_subset_reference_partitions).strip() == "":
        test_subset_reference_partitions = _default_test_subset_reference_partitions(split_type)
    else:
        test_subset_reference_partitions = str(raw_test_subset_reference_partitions)

    if split_type == "random":
        return RandomSplit(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)

    if split_type == "species":
        species = split_cfg.get("species")
        if not species:
            raise ValueError("split_runtime.type=species requires split_runtime.species")
        test_species_raw = split_cfg.get("test_species")
        test_species: Optional[str | list[str]]
        if isinstance(test_species_raw, str):
            parts = [p.strip() for p in test_species_raw.split(",") if p.strip()]
            test_species = parts if len(parts) > 1 else (parts[0] if parts else None)
        else:
            test_species = test_species_raw

        return SpeciesSplit(
            species=str(species),
            test_species=test_species,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    if split_type == "temporal":
        if strategy_name in {"three_way", "temporal_3way", "three_way_temporal"}:
            return ThreeWayTemporalSplit(test_ratio=0.0, val_ratio=val_ratio, seed=seed)
        return TemporalSplit(test_ratio=0.0, val_ratio=val_ratio, seed=seed)

    if split_type == "three_way_temporal":
        return ThreeWayTemporalSplit(test_ratio=0.0, val_ratio=val_ratio, seed=seed)

    if split_type == "sequence_similarity":
        thresholds = _parse_thresholds(split_cfg.get("thresholds"), default=[0.4, 0.5, 0.7, 0.95])
        return SequenceSimilaritySplit(
            thresholds=thresholds,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            n_jobs=int(split_cfg.get("num_workers", 8)),
            test_subset_reference_partitions=test_subset_reference_partitions,
        )

    if split_type == "structural_similarity":
        thresholds = _parse_thresholds(split_cfg.get("thresholds"), default=[0.4, 0.5, 0.7, 0.95])
        work_dir_raw = split_cfg.get("work_dir")
        work_dir = Path(str(work_dir_raw)).expanduser() if work_dir_raw else output_dir / "foldseek_work"
        # qtm_score: TM-score normalised by the query (test) chain; "pident" (the FoldseekBaseline default)
        # would make the split and its subsets sequence-identity based.
        foldseek = FoldseekBaseline(
            work_dir=str(work_dir),
            similarity_metric=str(split_cfg.get("foldseek_metric", "qtm_score")),
            k=int(split_cfg.get("foldseek_k", 1000)),
        )
        return StructuralSimilaritySplit(
            thresholds=thresholds,
            foldseek=foldseek,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            num_workers=int(split_cfg.get("num_workers", 8)),
            query_suffix=str(split_cfg.get("query_suffix", ".cif")),
            test_subset_reference_partitions=test_subset_reference_partitions,
        )

    if split_type == "temporal_similarity_stratified":
        work_dir_raw = split_cfg.get("work_dir")
        work_dir = Path(str(work_dir_raw)).expanduser() if work_dir_raw else output_dir / "split_work"
        return TemporalSimilarityStratifiedSplit(
            val_ratio=val_ratio,
            seed=seed,
            num_workers=int(split_cfg.get("num_workers", 8)),
            query_suffix=str(split_cfg.get("query_suffix", ".cif")),
            omit_structurally_unknown=bool(split_cfg.get("omit_structurally_unknown", False)),
            work_dir=str(work_dir),
            foldseek_kwargs={"similarity_metric": "tm_score"},
        )

    if split_type == "similarity_stratified":
        work_dir_raw = split_cfg.get("work_dir")
        work_dir = Path(str(work_dir_raw)).expanduser() if work_dir_raw else output_dir / "split_work"
        return SimilarityStratifiedSplit(
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            num_workers=int(split_cfg.get("num_workers", 8)),
            query_suffix=str(split_cfg.get("query_suffix", ".cif")),
            work_dir=str(work_dir),
            test_subset_reference_partitions=test_subset_reference_partitions,
            omit_structurally_unknown=bool(split_cfg.get("omit_structurally_unknown", False)),
            foldseek_kwargs={"similarity_metric": "tm_score"},
        )

    raise ValueError(
        f"Unsupported split_runtime.type='{split_type}'. "
        "Expected one of: random, species, temporal, three_way_temporal, "
        "sequence_similarity, structural_similarity, temporal_similarity_stratified, "
        "similarity_stratified."
    )


def run_runtime_split(
    split_cfg: Optional[DictConfig],
    dataset_cfg: DictConfig,
    *,
    default_output_dir: Path,
) -> Optional[Path]:
    """Run optional runtime split and return split directory when enabled."""
    if not _split_enabled(split_cfg):
        return None

    assert split_cfg is not None
    output_raw = split_cfg.get("output_dir")
    output_dir = Path(str(output_raw)).expanduser() if output_raw else default_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_t0 = _resolve_dataset_ref(
        split_cfg.get("dataset"),
        fallback_name=dataset_cfg.get("dataset_name"),
    )
    if dataset_t0 is None:
        source = dataset_cfg.get("source")
        if source:
            dataset_t0 = _resolve_dataset_ref(str(source))
    if dataset_t0 is None:
        raise ValueError(
            "Unable to resolve runtime split dataset. Set split_runtime.dataset "
            "or dataset.source/dataset.dataset_name."
        )

    dataset_t1 = _resolve_dataset_ref(split_cfg.get("dataset_t1"))
    dataset_t2 = _resolve_dataset_ref(split_cfg.get("dataset_t2"))
    dataset_similarity = _resolve_dataset_ref(split_cfg.get("dataset_similarity"))
    if dataset_similarity is None and split_cfg.get("dataset_similarity_partition"):
        dataset_similarity = dataset_t0

    split_type = _normalize_split_type(str(split_cfg.get("type", "random")))
    if split_type in {"temporal", "three_way_temporal"} and not dataset_t1:
        raise ValueError(f"split_runtime.type={split_type} requires split_runtime.dataset_t1")
    if split_type == "three_way_temporal" and not dataset_t2:
        raise ValueError("split_runtime.type=three_way_temporal requires split_runtime.dataset_t2")
    if split_type in {"structural_similarity", "temporal_similarity_stratified", "similarity_stratified"} and not split_cfg.get("structures_dir"):
        raise ValueError(f"split_runtime.type={split_type} requires split_runtime.structures_dir")

    annotations = bool(split_cfg.get("annotations", True))
    sequences = bool(split_cfg.get("sequences", True))
    if not annotations or not sequences:
        raise ValueError(
            "split_runtime.annotations and split_runtime.sequences must be true "
            "so train/baseline can load generated split files."
        )

    strategy = _build_split_strategy(split_cfg, output_dir)

    runner_cfg = RunnerConfig(
        dataset=str(dataset_t0),
        dataset_t1=str(dataset_t1) if dataset_t1 else None,
        dataset_t2=str(dataset_t2) if dataset_t2 else None,
        dataset_similarity=str(dataset_similarity) if dataset_similarity else None,
        dataset_partition=(
            str(split_cfg.get("dataset_partition"))
            if split_cfg.get("dataset_partition")
            else None
        ),
        dataset_similarity_partition=(
            str(split_cfg.get("dataset_similarity_partition"))
            if split_cfg.get("dataset_similarity_partition")
            else None
        ),
        output_path=str(output_dir),
        structures_dir=str(split_cfg.get("structures_dir")) if split_cfg.get("structures_dir") else None,
        go_obo_path=(
            str(split_cfg.get("go_obo_path"))
            if split_cfg.get("go_obo_path")
            else str(dataset_cfg.get("go_obo_path"))
            if dataset_cfg.get("go_obo_path")
            else None
        ),
        support_threshold=(
            int(split_cfg.get("support_threshold"))
            if split_cfg.get("support_threshold") is not None
            else int(dataset_cfg.get("support_threshold"))
            if dataset_cfg.get("support_threshold") is not None
            else None
        ),
        protein_ids=bool(split_cfg.get("protein_ids", True)),
        annotations=annotations,
        sequences=sequences,
        annotation_format=str(split_cfg.get("annotation_format", "cafa5")),
    )

    logger.info(
        "Running runtime split type=%s dataset=%s dataset_partition=%s dataset_similarity=%s "
        "dataset_similarity_partition=%s dataset_t1=%s dataset_t2=%s output_dir=%s",
        split_type,
        dataset_t0,
        runner_cfg.dataset_partition,
        dataset_similarity,
        runner_cfg.dataset_similarity_partition,
        dataset_t1,
        dataset_t2,
        output_dir,
    )
    run_split_from_paths(strategy, runner_cfg)
    return output_dir
