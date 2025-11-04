import hydra
import logging
import pandas as pd
from omegaconf import DictConfig
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.data.dataset import ProteinDataset
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from profuse.models.baselines.factory import BaselineConfig, create_baseline
from tqdm import tqdm
from sklearn.model_selection import train_test_split
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# @hydra.main(config_path="conf/model", config_name="default_model.yaml")
@hydra.main(config_path="conf", config_name="baseline", version_base="1.1")
def main(cfg: DictConfig):
    """Main function to train and evaluate alignment-like baseline models. 
    Expected config structure:

        dataset:
          source: path/to/data  # directory or file, depending on format/benchmark
          format: cafa5|pdbch|json  # used when dataset_name is not set
          aspect: MFO|BPO|CCO
          dataset_name: null|<benchmark_name>
          download_if_missing: true

        alignment:
          baseline_type: blast|diamond|...
          scoring_scheme: best_hit
          k: 5
          e_value: 1e-3
          sensitivity: sensitive
          blast_exe: blastp
          diamond_exe: diamond
          mmseqs_exe: mmseqs
          max_predictions: 100
          coverage_threshold: 0.5
          work_dir: ./models/baselines/alignment_based
          db_basename: database
          test_size: 10
          random_seed: 42
          output: results/blast
    """

    mgr = ProteinDatasetManager(
        source=cfg.dataset.get("source", None),
        format=cfg.dataset.get("format", None),
        aspect=cfg.dataset.get("aspect", None),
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
        # Use current val as test; build a new val from combined train data
        test_dataset = val_dataset
    elif val_dataset.get_total_proteins() == 0:
        logger.warning(
            "No validation dataset available; using train dataset for evaluation "
            "and applying random_split for a new test split."
        )
        # TODO: consider integrating splitting strategies.
        train_records, test_records = train_test_split(
            train_dataset,
            test_size=0.1,
            random_state=42
        )
        train_dataset = ProteinDataset.from_records(train_records)
        test_dataset = ProteinDataset.from_records(test_records)

    logger.info("Train dataset size: %d", len(train_dataset.records))
    logger.info("Test dataset size: %d", len(test_dataset.records))


    baseline_cfg = BaselineConfig(
        baseline_type=cfg.baseline.baseline_type,
        scoring_scheme=cfg.baseline.get("scoring_scheme", "best_hit"),
        k=cfg.baseline.get("k", 5),
        max_predictions=cfg.baseline.get("max_predictions", 100),
        e_value=cfg.baseline.get("e_value", 1e-3),
        coverage_threshold=cfg.baseline.get("coverage_threshold", 0.5),
        sensitivity=cfg.baseline.get("sensitivity", "sensitive"),
        blast_exe=cfg.baseline.get("blast_exe", "blastp"),
        diamond_exe=cfg.baseline.get("diamond_exe", "diamond"),
        mmseqs_exe=cfg.baseline.get("mmseqs_exe", "mmseqs"),
        work_dir=cfg.baseline.get("work_dir", "./models/baselines/alignment_based"),
        db_basename=cfg.baseline.get("db_basename", "database"),
    )

    log.info(f"Baseline config: {baseline_cfg.to_dict()}")
    model = create_baseline(baseline_cfg)

    log.info(
        f"Training {baseline_cfg.baseline_type} baseline on "
        f"{len(train_dataset.records)} proteins"
    )
    model.train(train_dataset)
    log.info("Baseline training completed")

    # TODO: I don't get this logic, why only a subset of test records?
    # For non-naive baselines: allow self-hits only within this subset, as in your script
    # if baseline_cfg.baseline_type != "naive" and hasattr(model, "train_records"):
    #     for vid, record in val_dataset.records.items():
    #         if vid in test_subset:
    #             model.train_records[vid] = record

    logger.info(
        "Generating predictions for %d test proteins...",
        len(test_dataset.records),
    )

     
    predictions = []

    for protein_id, record in tqdm(test_dataset.records.items()):
        # TODO: This part better be handled within predict function.
        if baseline_cfg.baseline_type != "naive" and hasattr(model, "train_records"):
            model.train_records[protein_id] = record

        term_scores = model.predict_with_scores(protein_id)

        for term, score in term_scores:
            predictions.append((protein_id, term, score))

    df = pd.DataFrame(predictions)

    dataset_name = cfg.dataset.get("name", "dataset")
    default_output_root = f"./results/{dataset_name}"
    output_root = cfg.baseline.get("output", default_output_root)

    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{baseline_cfg.baseline_type}_predictions.csv"
    df.to_csv(output_path, index=False)

    logger.info(
        "Predictions saved to %s (total %d rows for %d test proteins)",
        output_path,
        len(predictions),
        len(test_dataset.records),
    )

if __name__ == "__main__":
    main()
