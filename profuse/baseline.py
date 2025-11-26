import logging
from pathlib import Path
from typing import List, Tuple

import hydra
import pandas as pd
from sklearn.model_selection import train_test_split
from omegaconf import DictConfig
from tqdm import tqdm

from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.factory import BaselineConfig, create_baseline
from profuse.models.baselines.base import Baseline


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_baseline(
    model: Baseline,
    test_dataset: ProteinDataset,
    with_scores: bool = True,
    num_workers: int = 0,
):
    """
    Returns:
        If with_scores=True:
            List[(protein_id, GO_term, score)]
        else:
            List[(protein_id, GO_term)]
    """
    items = list(test_dataset.records.items())

    # Sequential
    if not num_workers or num_workers <= 1:
        if with_scores:
            results: List[Tuple[str, str, float]] = []
            for pid, rec in tqdm(items, desc="Evaluating baseline"):
                for term, score in model.predict_with_scores(pid, rec):
                    results.append((rec.uid, term, score))
            return results
        else:
            results: List[Tuple[str, str]] = []
            for pid, rec in tqdm(items, desc="Evaluating baseline"):
                for term in model.predict(pid, rec):
                    results.append((rec.uid, term))
            return results

    # Parallel
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        if with_scores:
            futures = {
                ex.submit(model.predict_with_scores, pid, rec): rec
                for pid, rec in items
            }
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc="Evaluating baseline"):
                rec = futures[fut]
                for term, score in fut.result():
                    results.append((rec.uid, term, score))
        else:
            futures = {
                ex.submit(model.predict, pid, rec): rec
                for pid, rec in items
            }
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc="Evaluating baseline"):
                rec = futures[fut]
                for term in fut.result():
                    results.append((rec.uid, term))

    return results


@hydra.main(config_path="conf", config_name="baseline", version_base="1.1")
def main(cfg: DictConfig):
    """
    Unified script for:
      - train_eval mode: train baseline on a benchmark dataset and evaluate on test split
      - inference mode: load sequences from FASTA and run baseline inference only

    Switch by:
        mode: train_eval | inference

    In train_eval mode, use ProteinDatasetManager (your original behavior).
    In inference mode, use ProteinDataset.load_sequences(fasta_path).
    """

    mode = cfg.get("mode", "train_eval")
    fasta_path = cfg.dataset.get("fasta_path", None)

    # ------------------------------------------------------------------ #
    # Build baseline config 
    # ------------------------------------------------------------------ #
    baseline_cfg = BaselineConfig(
        baseline_type=cfg.baseline.baseline_type,
        scoring_scheme=cfg.baseline.get("scoring_scheme", "bitscore"),
        k=cfg.baseline.get("k", None),
        max_predictions=cfg.baseline.get("max_predictions", -1),
        e_value=cfg.baseline.get("e_value", None),
        coverage_threshold=cfg.baseline.get("coverage_threshold", None),
        sensitivity=cfg.baseline.get("sensitivity", "sensitive"),
        blast_exe=cfg.baseline.get("blast_exe", "blastp"),
        diamond_exe=cfg.baseline.get("diamond_exe", "diamond"),
        mmseqs_exe=cfg.baseline.get("mmseqs_exe", "mmseqs"),
        work_dir=cfg.baseline.get("work_dir", "./baselines"),
        db_basename=cfg.baseline.get("db_basename", "db"),
    )

    logger.info(f"Baseline config: {baseline_cfg.to_dict()}")
    model = create_baseline(baseline_cfg)

    # Optional: pass aspect to model if it needs it
    aspect = cfg.dataset.get("aspect", None)
    if aspect is not None and hasattr(model, "set_aspect"):
        model.set_aspect(aspect)

    # ------------------------------------------------------------------ #
    # INFERENCE MODE: load queries from FASTA, no training
    # ------------------------------------------------------------------ #
    if mode == "inference" or fasta_path:
        fasta_path = Path(fasta_path)
        if not fasta_path.is_file():
            raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

        logger.info("Running in INFERENCE mode.")
        logger.info("Loading sequences from FASTA: %s", fasta_path)

        # *** key requirement ***
        test_dataset = ProteinDataset.load_sequences(str(fasta_path))
        logger.info("Loaded %d query proteins from FASTA", len(test_dataset.records))

        logger.info(
            "Generating predictions for %d query proteins...",
            len(test_dataset.records),
        )
        predictions = evaluate_baseline(
            model=model,
            test_dataset=test_dataset,
            with_scores=True,
            num_workers=cfg.baseline.get("num_workers", 0),
        )

        # Output path
        dataset_name = cfg.dataset.get("dataset_name", "inference")
        exp_name = cfg.get("exp_name", baseline_cfg.baseline_type)
        output_root = cfg.baseline.get(
            "work_dir",
            f"models/{dataset_name}/{aspect}/{exp_name}",
        )

        output_dir = Path(output_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "predictions.csv"

        df = pd.DataFrame(predictions, columns=["protein_id", "go_term", "score"])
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
        format=cfg.dataset.get("format", None),
        aspect=aspect,
        dataset_name=cfg.dataset.get("dataset_name", None),
        download_if_missing=cfg.dataset.get("download_if_missing", True),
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
    elif val_dataset.get_total_proteins() == 0:
        logger.warning(
            "No validation dataset available; using train dataset for evaluation "
            "and applying random_split for a new test split."
        )
        train_records, test_records = train_test_split(
            train_dataset,
            test_size=0.1,
            random_state=42,
        )
        train_dataset = ProteinDataset.from_records(train_records)
        test_dataset = ProteinDataset.from_records(test_records)

    logger.info("Train dataset size: %d", len(train_dataset.records))
    logger.info("Test dataset size: %d", len(test_dataset.records))

    logger.info(
        "Training %s baseline on %d proteins",
        baseline_cfg.baseline_type,
        len(train_dataset.records),
    )
    model.train(train_dataset)
    logger.info("Baseline training completed")

    logger.info(
        "Generating predictions for %d test proteins...",
        len(test_dataset.records),
    )
    predictions = evaluate_baseline(
        model=model,
        test_dataset=test_dataset,
        with_scores=True,
        num_workers=cfg.baseline.get("num_workers", 8),
    )

    df = pd.DataFrame(predictions, columns=["protein_id", "go_term", "score"])

    dataset_name = cfg.dataset.get("dataset_name", "dataset")
    exp_name = cfg.get("exp_name", baseline_cfg.baseline_type)
    output_root = cfg.baseline.get(
        "work_dir",
        f"models/{dataset_name}/{aspect}/{exp_name}",
    )

    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "predictions.csv"
    df.to_csv(output_path, index=False)

    logger.info(
        "Predictions saved to %s (total %d rows for %d test proteins)",
        output_path,
        len(predictions),
        len(test_dataset.records),
    )

    # Optional HF Hub push
    if cfg.baseline.get("push_to_hub", False):
        repo_id = f'{cfg.baseline.hub_repo_prefix}/{dataset_name}_{baseline_cfg.baseline_type}'
        model.push_to_hub(
            repo_id=repo_id,
            commit_message="Alignment-based baseline artifacts",
            private=True,
        )
        logger.info(f"Pushed model artifacts to HF Hub: {repo_id}")


if __name__ == "__main__":
    main()
