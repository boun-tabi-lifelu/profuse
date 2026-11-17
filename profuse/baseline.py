import logging
from pathlib import Path
from typing import Optional

import hydra
import pandas as pd
from sklearn.model_selection import train_test_split
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.runtime_split import run_runtime_split
from profuse.models.baselines.factory import BaselineConfig, create_baseline
from profuse.models.baselines.base import Baseline
from profuse.models.baselines.foldseek import FoldseekBaseline



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_baseline_repo_id(
    baseline_cfg: DictConfig,
    *,
    dataset_name: Optional[str],
    baseline_type: str,
) -> Optional[str]:
    explicit_repo_id = baseline_cfg.get("hub_repo_id", None)
    if explicit_repo_id:
        return explicit_repo_id

    repo_prefix = baseline_cfg.get("hub_repo_prefix", None)
    if repo_prefix and dataset_name:
        return f"{repo_prefix}/{dataset_name}_{baseline_type}"

    return None


def _load_baseline_from_hub_if_requested(
    model: Baseline,
    cfg: DictConfig,
    *,
    dataset_name: Optional[str],
    baseline_type: str,
) -> Baseline:
    if not cfg.baseline.get("load_from_hub", False):
        return model

    repo_id = _resolve_baseline_repo_id(
        cfg.baseline,
        dataset_name=dataset_name,
        baseline_type=baseline_type,
    )
    if not repo_id:
        raise ValueError(
            "baseline.load_from_hub=true requires baseline.hub_repo_id "
            "(or baseline.hub_repo_prefix + dataset.dataset_name)."
        )

    model_cls = type(model)
    if not hasattr(model_cls, "from_pretrained"):
        raise TypeError(
            f"Baseline type '{baseline_type}' does not support HF Hub artifact loading."
        )

    logger.info("Loading baseline artifacts from HF Hub repo: %s", repo_id)
    loaded = model_cls.from_pretrained(
        repo_id,
        revision=cfg.baseline.get("hub_revision", None),
        cache_dir=cfg.baseline.get("hub_cache_dir", None),
        token=cfg.baseline.get("hub_token", None),
        local_files_only=bool(cfg.baseline.get("hub_local_files_only", False)),
    )
    logger.info("Loaded baseline artifacts from HF Hub repo: %s", repo_id)
    return loaded


def _push_baseline_to_hub_if_requested(
    model: Baseline,
    cfg: DictConfig,
    *,
    dataset_name: Optional[str],
    baseline_type: str,
) -> None:
    if not cfg.baseline.get("push_to_hub", False):
        return

    if not hasattr(model, "push_to_hub"):
        raise TypeError(
            f"Baseline type '{baseline_type}' does not support HF Hub artifact push."
        )

    repo_id = _resolve_baseline_repo_id(
        cfg.baseline,
        dataset_name=dataset_name,
        baseline_type=baseline_type,
    )
    if not repo_id:
        raise ValueError(
            "baseline.push_to_hub=true requires baseline.hub_repo_id "
            "(or baseline.hub_repo_prefix + dataset.dataset_name)."
        )

    model.push_to_hub(
        repo_id=repo_id,
        commit_message=cfg.baseline.get(
            "hub_commit_message", "Alignment-based baseline artifacts"
        ),
        private=bool(cfg.baseline.get("hub_private", True)),
        token=cfg.baseline.get("hub_token", None),
    )
    logger.info("Pushed baseline artifacts to HF Hub: %s", repo_id)


def _foldseek_aligner(model: Baseline) -> Optional[FoldseekBaseline]:
    """The Foldseek baseline doing the searches: the model itself or its aligner."""
    for candidate in (model, getattr(model, "aligner", None)):
        if isinstance(candidate, FoldseekBaseline):
            return candidate
    return None


def _resolve_foldseek_structures_dir(
    cfg: DictConfig,
    mgr: Optional[ProteinDatasetManager] = None,
) -> Path:
    candidates = [
        cfg.dataset.get("structure_raw_dir", None),
        getattr(mgr, "root", None) if mgr is not None else None,
        cfg.dataset.get("source", None),
    ]

    for candidate in candidates:
        if not candidate:
            continue

        path = Path(str(candidate)).expanduser()
        if path.exists():
            return path

    raise FileNotFoundError(
        "Foldseek baseline requires accessible structure files. Set "
        "`dataset.structure_raw_dir` or `dataset.source` to a directory that "
        "contains the structure files referenced by the dataset."
    )


def _build_foldseek_query_dataset(
    query_input_dir: Path,
    *,
    structure_suffix: str,
    fasta_path: Optional[Path] = None,
) -> ProteinDataset:
    if not query_input_dir.is_dir():
        raise FileNotFoundError(
            f"Foldseek query_input_dir does not exist or is not a directory: {query_input_dir}"
        )

    query_files = sorted(query_input_dir.glob(f"*{structure_suffix}"))
    if not query_files:
        raise FileNotFoundError(
            f"No query structures matching '*{structure_suffix}' were found in "
            f"{query_input_dir}."
        )

    sequences = (
        ProteinDataset.load_sequences(str(fasta_path))
        if fasta_path is not None
        else {}
    )
    records = [
        ProteinRecord(
            uid=path.name[: -len(structure_suffix)],
            sequence=sequences.get(path.name[: -len(structure_suffix)]),
        )
        for path in query_files
    ]
    return ProteinDataset.from_records(records)


@hydra.main(config_path="conf", config_name="baseline", version_base="1.1")
def main(cfg: DictConfig):
    """
    Unified script for:
      - train_eval mode: train baseline on a benchmark dataset and evaluate on test split
      - inference mode: load sequences from FASTA and run baseline inference only

    Switch by:
        mode: train_eval | inference

    In train_eval mode, use ProteinDatasetManager (your original behavior).
    In inference mode, sequence baselines consume FASTA queries while Foldseek
    consumes a query structure directory.
    """

    mode = cfg.get("mode", "train_eval")
    fasta_path = cfg.dataset.get("fasta_path", None)
    logger.info("Starting baseline script in %s mode", mode)

    # ------------------------------------------------------------------ #
    # Build baseline config 
    # ------------------------------------------------------------------ #
    baseline_cfg = BaselineConfig(
        baseline_type=cfg.baseline.baseline_type,
        scoring_scheme=cfg.baseline.get("scoring_scheme", "bitscore"),
        k=cfg.baseline.get("k", 5),
        max_predictions=cfg.baseline.get("max_predictions", -1),
        e_value=cfg.baseline.get("e_value", 1e-3),
        coverage_threshold=cfg.baseline.get("coverage_threshold", None),
        sensitivity=cfg.baseline.get("sensitivity", "sensitive"),
        blast_exe=cfg.baseline.get("blast_exe", "blastp"),
        diamond_exe=cfg.baseline.get("diamond_exe", "diamond"),
        mmseqs_exe=cfg.baseline.get("mmseqs_exe", "mmseqs"),
        foldseek_exe=cfg.baseline.get("foldseek_exe", "foldseek"),
        foldseek_sensitivity=cfg.baseline.get("foldseek_sensitivity", 9.5),
        foldseek_outfmt=cfg.baseline.get(
            "foldseek_outfmt",
            "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen,alntmscore,qtmscore",
        ),
        db_input_dir=cfg.baseline.get("db_input_dir", None),
        query_input_dir=cfg.baseline.get("query_input_dir", None),
        structure_suffix=cfg.baseline.get("structure_suffix", ".pdb"),
        similarity_metric=cfg.baseline.get("similarity_metric", "pident"),
        foldseek_use_gpu=cfg.baseline.get("foldseek_use_gpu", None),
        aligner=cfg.baseline.get("aligner", "diamond"),
        diffusion_lambda=cfg.baseline.get("diffusion_lambda", 1.0),
        identity_cutoff=cfg.baseline.get("identity_cutoff", 0.1),
        prior_predictions=cfg.baseline.get("prior_predictions", None),
        prior_label_map=cfg.baseline.get("prior_label_map", None),
        min_score=cfg.baseline.get("min_score", 0.0),
        work_dir=cfg.baseline.get("work_dir", "./baselines"),
        db_basename=cfg.baseline.get("db_basename", "db"),
    )

    logger.info(f"Baseline config: {baseline_cfg.to_dict()}")
    model = create_baseline(baseline_cfg)
    aspect = cfg.dataset.get("aspect", "MFO/BPO/CCO")
    dataset_name = cfg.dataset.get("dataset_name", None)
    load_from_hub = bool(cfg.baseline.get("load_from_hub", False))

    if mode == "train_eval":
        output_dir_cfg = cfg.get("output_dir")
        if output_dir_cfg and output_dir_cfg != "/path/to/custom/output":
            default_split_dir = Path(output_dir_cfg) / "splits"
        else:
            default_split_dir = Path(baseline_cfg.work_dir) / "splits"

        split_dir = run_runtime_split(
            cfg.get("split_runtime"),
            cfg.dataset,
            default_output_dir=default_split_dir,
        )
        if split_dir is not None:
            logger.info("Using runtime-generated split at %s", split_dir)
            OmegaConf.update(cfg, "dataset.source", str(split_dir), force_add=True)
            OmegaConf.update(cfg, "dataset.format", None, force_add=True)
            OmegaConf.update(cfg, "dataset.dataset_name", None, force_add=True)
            OmegaConf.update(cfg, "dataset.download_if_missing", False, force_add=True)

    # ------------------------------------------------------------------ #
    # INFERENCE MODE: load queries from FASTA, no training (if DB not exist, train to create DB)
    # ------------------------------------------------------------------ #
    if mode == "inference":
        logger.info("Running in INFERENCE mode.")

        is_foldseek = _foldseek_aligner(model) is not None
        query_dir: Optional[Path] = None
        if fasta_path is not None:
            fasta_path = Path(fasta_path)

        if is_foldseek:
            query_dir_raw = cfg.baseline.get("query_input_dir", None)
            if not query_dir_raw:
                raise ValueError(
                    "mode='inference' with a Foldseek baseline or aligner "
                    "requires cfg.baseline.query_input_dir."
                )

            query_dir = Path(str(query_dir_raw)).expanduser()
            test_dataset = _build_foldseek_query_dataset(
                query_dir,
                structure_suffix=baseline_cfg.structure_suffix,
                fasta_path=fasta_path if fasta_path is not None else None,
            )
            logger.info(
                "Loaded %d Foldseek query structures from %s",
                len(test_dataset.records),
                query_dir,
            )
        else:
            if not fasta_path:
                raise ValueError(
                    "mode='inference' requires cfg.dataset.fasta_path to be set."
                )
            logger.info(f"Path exists: {fasta_path.exists()}")
            logger.info(f"Path is file: {fasta_path.is_file()}")

            if not fasta_path.is_file():
                raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

            logger.info("Loading sequences from FASTA: %s", fasta_path)

        if load_from_hub:
            model = _load_baseline_from_hub_if_requested(
                model,
                cfg,
                dataset_name=dataset_name,
                baseline_type=baseline_cfg.baseline_type,
            )
            if is_foldseek:
                foldseek = _foldseek_aligner(model)
                foldseek.query_input_dir = str(query_dir)
                foldseek.structure_suffix = baseline_cfg.structure_suffix
        else:
            # Check if training database exists, if not build it automatically
            train_records_path = Path(baseline_cfg.work_dir) / "train_records.pkl"
            if not train_records_path.exists():
                logger.warning("Training database not found at %s", train_records_path)

                if dataset_name is None:
                    raise ValueError(
                        "Training database not found and cfg.dataset.dataset_name is not set. "
                        "Either run training first (mode=train_eval) or provide dataset_name to auto-build."
                    )

                logger.info("Auto-building training database from dataset: %s", dataset_name)

                # Load training dataset
                mgr = ProteinDatasetManager(
                    source=cfg.dataset.get("source", None),
                    format=cfg.dataset.get("format", None),
                    aspect=aspect,
                    dataset_name=dataset_name,
                    download_if_missing=cfg.dataset.get("download_if_missing", True),
                    go_obo_path=cfg.dataset.get("go_obo_path", None),
                    support_threshold=cfg.dataset.get("support_threshold", None),
                )
                mgr.ensure_ready()

                train_dataset = ProteinDataset.from_records(mgr.get_split_records("train"))
                logger.info("Loaded %d training proteins", len(train_dataset.records))

                # Train the model (builds database)
                logger.info(
                    "Training %s baseline on %d proteins...",
                    baseline_cfg.baseline_type,
                    len(train_dataset.records),
                )
                if is_foldseek:
                    foldseek = _foldseek_aligner(model)
                    structures_dir = _resolve_foldseek_structures_dir(cfg, mgr)
                    foldseek.prepare_training_structure_dir(
                        train_dataset,
                        structures_dir=structures_dir,
                        structure_suffix=baseline_cfg.structure_suffix,
                    )
                    foldseek.query_input_dir = str(query_dir)
                    foldseek.structure_suffix = baseline_cfg.structure_suffix
                model.train(train_dataset)
                logger.info("Training database built successfully!")
            else:
                logger.info("Found existing training database at %s", train_records_path)
                if is_foldseek:
                    foldseek = _foldseek_aligner(model)
                    foldseek.query_input_dir = str(query_dir)
                    foldseek.structure_suffix = baseline_cfg.structure_suffix

        if hasattr(model, "ensure_train_records_loaded"):
            model.ensure_train_records_loaded()

        if not is_foldseek:
            sequences = ProteinDataset.load_sequences(str(fasta_path))
            test_dataset = ProteinDataset.from_records([
                ProteinRecord(uid=uid, sequence=seq) for uid, seq in sequences.items()
            ])
            logger.info("Loaded %d query proteins from FASTA", len(test_dataset.records))

        logger.info(
            "Generating predictions for %d query proteins...",
            len(test_dataset.records),
        )

        logger.info(f"{cfg.baseline.get('num_workers', 0)} workers specified.")

        predictions = model.evaluate_dataset(
            dataset=test_dataset,
            with_scores=True,
            num_workers=cfg.baseline.get("num_workers", 0),
            desc="Evaluating baseline (inference)",
        )
        # Output path
        dataset_name = cfg.dataset.get("dataset_name", "inference")
        exp_name = cfg.get("exp_name", baseline_cfg.baseline_type)
        
        # Check if output_dir is provided and is not a placeholder
        output_dir_cfg = cfg.get("output_dir")
        if output_dir_cfg and output_dir_cfg != "/path/to/custom/output":
            output_root = output_dir_cfg
        else:
            output_root = cfg.baseline.get(
                "work_dir",
                f"models/{dataset_name}/{aspect}/{exp_name}",
            )

        output_dir = Path(output_root)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename with incremental numbering if file exists
        base_filename = f"predictions_{aspect}_{baseline_cfg.baseline_type}.csv"
        output_path = output_dir / base_filename
        
        if output_path.exists():
            counter = 1
            while output_path.exists():
                output_path = output_dir / f"predictions_{aspect}_{baseline_cfg.baseline_type}_{counter}.csv"
                counter += 1

        df = pd.DataFrame(predictions, columns=["protein_id", "go_term_id", "score"])
        df.to_csv(output_path, index=False)

        logger.info(
            "Inference predictions saved to %s (total %d rows for %d proteins)",
            output_path,
            len(predictions),
            len(test_dataset.records),
        )
        return

    # ------------------------------------------------------------------ #
    # TRAIN_EVAL MODE: load dataset splits, train and evaluate
    # ------------------------------------------------------------------ #
    logger.info("Running in TRAIN_EVAL mode.")
    mgr = ProteinDatasetManager(
        source=cfg.dataset.get("source", None),
        format=cfg.dataset.get("format", None),
        aspect=aspect,
        dataset_name=cfg.dataset.get("dataset_name", None),
        download_if_missing=cfg.dataset.get("download_if_missing", True),
        go_obo_path=cfg.dataset.get("go_obo_path", None),
        support_threshold=cfg.dataset.get("support_threshold", None),
    )
    mgr.ensure_ready()
    logger.info("Dataset loaded and ready.")

    train_dataset = ProteinDataset.from_records(mgr.get_split_records("train"))
    val_dataset = ProteinDataset.from_records(mgr.get_split_records("val"))
    test_dataset = ProteinDataset.from_records(mgr.get_split_records("test"))

    # Fallback logic for missing splits
    if test_dataset.get_total_proteins() == 0 and val_dataset.get_total_proteins() > 0:
        logger.warning(
            "No test dataset available; using validation dataset for evaluation "
        )
        test_dataset = val_dataset
    elif val_dataset.get_total_proteins() == 0 and test_dataset.get_total_proteins() == 0:
        logger.warning(
            "No validation dataset available; using train dataset for evaluation "
            "and applying random_split for a new test split."
        )
        all_records = list(train_dataset.records.values())
        train_records, test_records = train_test_split(
            all_records,
            test_size=0.1,
            random_state=42,
        )
        train_dataset = ProteinDataset.from_records(train_records)
        test_dataset = ProteinDataset.from_records(test_records)

    if cfg.baseline.get("include_val_in_reference", False) and test_dataset is not val_dataset:
        # SPROF-GO's label diffusion references train + val annotations.
        train_dataset = ProteinDataset.from_records(
            list(train_dataset.records.values()) + list(val_dataset.records.values())
        )
        logger.info("Reference set includes the validation split.")

    logger.info("Train dataset size: %d", len(train_dataset.records))
    logger.info("Test dataset size: %d", len(test_dataset.records))

    logger.info(
        "Training %s baseline on %d proteins",
        baseline_cfg.baseline_type,
        len(train_dataset.records),
    )
    foldseek = _foldseek_aligner(model)
    if foldseek is not None:
        structures_dir = _resolve_foldseek_structures_dir(cfg, mgr)
        foldseek.prepare_dataset_structure_dirs(
            train_dataset,
            test_dataset,
            structures_dir=structures_dir,
            structure_suffix=baseline_cfg.structure_suffix,
        )
    model.train(train_dataset)
    logger.info("Baseline training completed")

    logger.info(
        "Generating predictions for %d test proteins...",
        len(test_dataset.records),
    )
    logger.info(f"{cfg.baseline.get('num_workers', 0)} workers specified.")
    predictions = model.evaluate_dataset(
            dataset=test_dataset,
            with_scores=True,
            num_workers=cfg.baseline.get("num_workers", 0),
            desc="Evaluating baseline (inference)",
    )

    df = pd.DataFrame(predictions, columns=["protein_id", "go_term_id", "score"])

    dataset_name = cfg.dataset.get("dataset_name", "dataset")
    exp_name = cfg.get("exp_name", baseline_cfg.baseline_type)
    
    # Check if output_dir is provided and is not a placeholder
    output_dir_cfg = cfg.get("output_dir")
    if output_dir_cfg and output_dir_cfg != "/path/to/custom/output":
        output_root = output_dir_cfg
    else:
        output_root = cfg.baseline.get(
            "work_dir",
            f"models/{dataset_name}/{aspect}/{exp_name}",
        )

    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename with incremental numbering if file exists
    base_filename = f"predictions_{aspect}_{baseline_cfg.baseline_type}.csv"
    output_path = output_dir / base_filename
    
    if output_path.exists():
        counter = 1
        while output_path.exists():
            output_path = output_dir / f"predictions_{aspect}_{baseline_cfg.baseline_type}_{counter}.csv"
            counter += 1
    df.to_csv(output_path, index=False)

    logger.info(
        "Predictions saved to %s (total %d rows for %d test proteins)",
        output_path,
        len(predictions),
        len(test_dataset.records),
    )

    # Optional HF Hub push
    _push_baseline_to_hub_if_requested(
        model,
        cfg,
        dataset_name=dataset_name,
        baseline_type=baseline_cfg.baseline_type,
    )


if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
