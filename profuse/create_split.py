"""
Hydra-based split creation module for profuse.

This module creates train/val/test splits from datasets using the new
strategy interface (in-memory ProteinDataset + SplitContext).

Usage:
    # Create 3-way temporal split
    python -m profuse.create_split split_creation=temporal_3way

    # Create 2-way temporal split
    python -m profuse.create_split split_creation=temporal_2way

    # Override parameters
    python -m profuse.create_split split_creation=temporal_3way \
        datasets.paths=[path1,path2,path3] \
        output.dir=my_splits
"""

import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from profuse.data.split import (
    RandomSplit,
    SimilarityStratifiedSplit,
    SequenceSimilaritySplit,
    StructuralSimilaritySplit,
    SpeciesSplit,
    TemporalSplit,
    ThreeWayTemporalSplit,
    TemporalSimilarityStratifiedSplit,
    RunnerConfig,
    run_split_from_paths,
    BaseSplitStrategy,
)
from profuse.models.baselines.foldseek import FoldseekBaseline

logger = logging.getLogger(__name__)


def _default_test_subset_reference_partitions(split_type: str) -> str:
    return "train,val" if split_type == "similarity_stratified" else "train"


def _resolve_split_cfg(cfg: DictConfig) -> DictConfig:
    """Accept flat, legacy nested, and nested-group split configs."""
    if "datasets" in cfg and "split" in cfg:
        return cfg
    if "split_creation" in cfg:
        return cfg.split_creation
    if "split" in cfg and isinstance(cfg.split, DictConfig) and "datasets" in cfg.split:
        return cfg.split
    return cfg


def build_split_strategy_and_runner(
    cfg: DictConfig,
    output_dir: Path,
) -> tuple[BaseSplitStrategy, RunnerConfig]:
    """Build the split strategy and runner config from resolved split config."""
    cfg = _resolve_split_cfg(cfg)

    split_cfg = cfg.split
    datasets_cfg = cfg.datasets

    dataset_paths = [str(Path(p).expanduser()) for p in datasets_cfg.paths]
    if not dataset_paths:
        raise ValueError("split_creation.datasets.paths must contain at least one dataset path.")

    split_type = str(split_cfg.type)
    similarity_split_types = {"sequence_similarity", "structural_similarity"}
    temporal_split_types = {"temporal", "three_way_temporal", "temporal_similarity_stratified"}
    preserve_test = bool(split_cfg.get("preserve_test", False))
    num_workers = int(split_cfg.get("num_workers", 1))

    dataset = dataset_paths[0]
    dataset_t1 = dataset_paths[1] if len(dataset_paths) > 1 and split_type in temporal_split_types else None
    dataset_t2 = dataset_paths[2] if len(dataset_paths) > 2 and split_type in {"temporal", "three_way_temporal"} else None

    dataset_similarity = None
    if split_type in similarity_split_types:
        similarity_path = datasets_cfg.get("similarity_path")
        if similarity_path:
            dataset_similarity = str(Path(str(similarity_path)).expanduser())
        elif len(dataset_paths) > 1:
            dataset_similarity = dataset_paths[1]

    structures_dir = None
    if datasets_cfg.get("structures_dir"):
        structures_dir = str(datasets_cfg.structures_dir)
    elif split_cfg.get("structures_dir"):
        structures_dir = str(split_cfg.structures_dir)

    dataset_partition = (
        str(datasets_cfg.partition)
        if datasets_cfg.get("partition") is not None
        else None
    )
    dataset_similarity_partition = (
        str(datasets_cfg.similarity_partition)
        if datasets_cfg.get("similarity_partition") is not None
        else None
    )
    raw_test_subset_reference_partitions = split_cfg.get("test_subset_reference_partitions")
    if raw_test_subset_reference_partitions is None or str(raw_test_subset_reference_partitions).strip() == "":
        test_subset_reference_partitions = _default_test_subset_reference_partitions(split_type)
    else:
        test_subset_reference_partitions = str(raw_test_subset_reference_partitions)

    test_ratio = float(split_cfg.get("test_ratio", 0.1))
    val_ratio = float(split_cfg.get("val_ratio", 0.1))
    seed = int(split_cfg.get("seed", 42))
    # temporal splits: evidence codes counted as experimental (None: TemporalSplit.EXP_CODES, the
    # 13-code CAFA 5 rule)
    raw_exp_codes = split_cfg.get("exp_codes")
    if isinstance(raw_exp_codes, str):
        exp_codes = [c.strip() for c in raw_exp_codes.split(",") if c.strip()]
    else:
        exp_codes = list(raw_exp_codes) if raw_exp_codes is not None else None
    raw_thresholds = split_cfg.get("thresholds", [0.4, 0.5, 0.7, 0.95])
    if isinstance(raw_thresholds, str):
        processed_thresholds = [float(t.strip()) for t in raw_thresholds.split(",") if t.strip()]
    else:
        processed_thresholds = [float(t) for t in raw_thresholds]
    if not processed_thresholds:
        processed_thresholds = [0.4, 0.5, 0.7, 0.95]

    strategy_cfg = split_cfg.get("strategy")
    if isinstance(strategy_cfg, DictConfig) and "_target_" in strategy_cfg:
        strategy: BaseSplitStrategy = instantiate(strategy_cfg)
    elif split_type == "random":
        strategy = RandomSplit(test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
    elif split_type == "species":
        species = split_cfg.get("species")
        if not species:
            raise ValueError("split_creation.split.species is required for species split.")
        strategy = SpeciesSplit(
            species=str(species),
            test_species=str(split_cfg.get("test_species")) if split_cfg.get("test_species") else None,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
    elif split_type == "sequence_similarity":
        strategy = SequenceSimilaritySplit(
            thresholds=processed_thresholds,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            n_jobs=num_workers,
            sequence_backend=str(split_cfg.get("sequence_backend", "mmseqs")),
            test_subset_reference_partitions=test_subset_reference_partitions,
        )
    elif split_type == "structural_similarity":
        if structures_dir is None:
            raise ValueError("split_creation requires structures_dir for structural_similarity.")

        structures_path = Path(structures_dir)
        preferred_exts = [".cif", ".mmcif", ".pdb", ".bcif"]
        detected_suffix = None
        for ext in preferred_exts:
            try:
                if any(structures_path.rglob(f"*{ext}")):
                    detected_suffix = ext
                    break
            except Exception:
                pass
        if detected_suffix is None:
            detected_suffix = ".cif"
            logger.warning(
                "Could not detect structure file extension in %s, defaulting to %s",
                structures_dir,
                detected_suffix,
            )
        else:
            logger.info("Detected structure file extension: %s", detected_suffix)

        foldseek = FoldseekBaseline(
            work_dir=str(output_dir / "foldseek_work"),
            # qtm_score: TM-score normalised by the query (test) chain. "pident" would make the split and its
            # subsets sequence-identity based (the default before 2026-11).
            similarity_metric=str(split_cfg.get("foldseek_metric", "qtm_score")),
            k=int(split_cfg.get("foldseek_k", 1000)),
        )
        strategy = StructuralSimilaritySplit(
            thresholds=processed_thresholds,
            foldseek=foldseek,
            query_suffix=detected_suffix,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            test_subset_reference_partitions=test_subset_reference_partitions,
            num_workers=num_workers,
        )
    elif split_type == "temporal":
        if dataset_t1 is None:
            raise ValueError("split_creation requires datasets.paths[1] for temporal split.")
        if dataset_t2 is not None:
            strategy = ThreeWayTemporalSplit(seed=seed, val_ratio=val_ratio, test_ratio=0.0, exp_codes=exp_codes)
        else:
            strategy = TemporalSplit(val_ratio=val_ratio, seed=seed, test_ratio=0.0, exp_codes=exp_codes)
    elif split_type == "three_way_temporal":
        if dataset_t1 is None or dataset_t2 is None:
            raise ValueError("split_creation requires three dataset paths for three_way_temporal split.")
        strategy = ThreeWayTemporalSplit(seed=seed, val_ratio=val_ratio, test_ratio=0.0, exp_codes=exp_codes)
    elif split_type == "temporal_similarity_stratified":
        if structures_dir is None:
            raise ValueError("split_creation requires structures_dir for temporal_similarity_stratified.")
        requested_foldseek_metric = str(split_cfg.get("foldseek_metric", "tm_score"))
        if requested_foldseek_metric.strip().lower() != "tm_score":
            logger.warning(
                "temporal_similarity_stratified uses tm_score for structural novelty. "
                "Overriding foldseek_metric=%s with tm_score.",
                requested_foldseek_metric,
            )
        strategy = TemporalSimilarityStratifiedSplit(
            val_ratio=val_ratio,
            seed=seed,
            num_workers=num_workers,
            query_suffix=str(split_cfg.get("query_suffix", ".cif")),
            omit_structurally_unknown=bool(split_cfg.get("omit_structurally_unknown", False)),
            work_dir=str(output_dir / "split_work"),
            foldseek_kwargs={"similarity_metric": "tm_score"},
        )
    elif split_type == "similarity_stratified":
        if structures_dir is None:
            raise ValueError("split_creation requires structures_dir for similarity_stratified.")
        requested_foldseek_metric = str(split_cfg.get("foldseek_metric", "tm_score"))
        if requested_foldseek_metric.strip().lower() != "tm_score":
            logger.warning(
                "similarity_stratified uses tm_score for structural novelty. "
                "Overriding foldseek_metric=%s with tm_score.",
                requested_foldseek_metric,
            )
        strategy = SimilarityStratifiedSplit(
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            num_workers=num_workers,
            query_suffix=str(split_cfg.get("query_suffix", ".cif")),
            work_dir=str(output_dir / "split_work"),
            test_subset_reference_partitions=test_subset_reference_partitions,
            omit_structurally_unknown=bool(split_cfg.get("omit_structurally_unknown", False)),
            foldseek_kwargs={"similarity_metric": "tm_score"},
        )
    else:
        raise ValueError(
            f"Unsupported split type '{split_type}'. "
            "Expected one of: random, species, sequence_similarity, structural_similarity, "
            "temporal, three_way_temporal, temporal_similarity_stratified, similarity_stratified."
        )

    if preserve_test:
        if split_type not in {"random", *similarity_split_types}:
            raise ValueError(
                "preserve_test is currently only supported for random, "
                "sequence_similarity, and structural_similarity splits."
            )
        if dataset_partition not in (None, "train"):
            raise ValueError("preserve_test requires datasets.partition=train or an omitted partition.")
        if dataset_similarity is not None or dataset_similarity_partition is not None:
            raise ValueError(
                "preserve_test cannot be combined with datasets.similarity_path, "
                "an extra similarity dataset path, or datasets.similarity_partition "
                "because the preserved test split is automatically subsetted against "
                "the generated train split."
            )
        dataset_partition = "train"
        dataset_similarity = None
        dataset_similarity_partition = None
        if not isinstance(strategy, (RandomSplit, SequenceSimilaritySplit, StructuralSimilaritySplit)):
            raise ValueError(
                "preserve_test requires a RandomSplit, SequenceSimilaritySplit, "
                "or StructuralSimilaritySplit strategy."
            )
        strategy.test_ratio = 0.0

    runner_cfg = RunnerConfig(
        dataset=dataset,
        dataset_t1=dataset_t1,
        dataset_t2=dataset_t2,
        dataset_similarity=dataset_similarity,
        dataset_partition=dataset_partition,
        dataset_similarity_partition=dataset_similarity_partition,
        preserve_test=preserve_test,
        output_path=str(output_dir),
        structures_dir=structures_dir,
        protein_ids=bool(split_cfg.get("protein_ids", True)),
        annotations=bool(split_cfg.get("annotations", True)),
        annotation_format=str(split_cfg.get("annotation_format", "cafa5")),
        sequences=bool(split_cfg.get("sequences", True)),
        go_obo_path=(
            str(datasets_cfg.get("go_obo_path"))
            if datasets_cfg.get("go_obo_path") is not None
            else None
        ),
        support_threshold=(
            int(datasets_cfg.get("support_threshold"))
            if datasets_cfg.get("support_threshold") is not None
            else None
        ),
        test_subset_manifest_name=str(split_cfg.get("test_subset_manifest_name", "test.csv")),
    )
    return strategy, runner_cfg


class SplitCreator:
    """Create train/val/test splits from datasets (Hydra)."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

        # Keep your previous convention but make it robust:
        # output_dir = <cfg.output.data_dir>/benchmarks/<cfg.split.output_name>
        # (If you prefer cfg.output.dir directly, you can switch easily)
        base = Path(self.cfg.output.data_dir) if "data_dir" in self.cfg.output else Path(self.cfg.output.dir)
        self.output_dir = base / "benchmarks" / self.cfg.split.output_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_split(self):
        logger.info("=" * 80)
        logger.info(f"Split type: {self.cfg.split.type}")
        logger.info("=" * 80)

        strategy, runner_cfg = build_split_strategy_and_runner(self.cfg, self.output_dir)
        # Execute
        result = run_split_from_paths(strategy, runner_cfg)

        logger.info("=" * 80)
        logger.info(f"Split created successfully: {self.output_dir}")
        logger.info(
            f"Sizes: train={len(result.train.records)} "
            f"val={len(result.val.records)} "
            f"test={len(result.test.records)} "
            f"subsets={list(result.test_subsets.keys())}"
        )
        logger.info("=" * 80)


@hydra.main(version_base="1.1", config_path="conf", config_name="create_split")
def main(cfg: DictConfig):
    logger.info("\n" + "=" * 80)
    logger.info("SPLIT CREATION CONFIGURATION")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80 + "\n")

    creator = SplitCreator(_resolve_split_cfg(cfg))
    creator.create_split()


if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
