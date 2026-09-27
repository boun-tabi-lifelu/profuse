import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import pandas as pd 
from profuse.data.modules.datamodule import ProteinDataModule, DatasetType
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.modules.base_dataset import SequenceDataset
from profuse.models.ensemble.base import GlobalFixedLabelSpace, MetaLearnerCombiner
from torch.utils.data import DataLoader
from typing import List, Tuple



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@hydra.main(config_path="conf", config_name="ensemble", version_base="1.1")
def main(cfg: DictConfig):
    """
    Modes:
      mode: inference   -> standard ensemble inference (no meta)
      mode: meta_train  -> collect member scores on `meta_split` (default val), fit
                           the meta-learner, save
      mode: meta_test   -> load meta-learner, run inference on test
      mode: meta_full   -> meta_train + meta_test in a single run

    Meta modes (and a MetaLearnerCombiner in inference mode) use the dataset's label
    map as a GlobalFixedLabelSpace, the order batch.labels uses.
         For FASTA inference (mode=inference only), expected config fragment:

    inference:
        source: fasta           # "dataset" or "fasta"
        fasta_path: path/to/queries.fasta
        batch_size: 16
        num_workers: 4
        output_csv: ensemble_fasta_pred.csv

    For dataset-based inference (default):

      inference:
        source: dataset
        ...
    """

    run_dir = Path(HydraConfig.get().run.dir)
    logger.info("Hydra run dir: %s", run_dir)
    logger.info("Hydra config:\n%s", OmegaConf.to_yaml(cfg))

    mode = getattr(cfg, "mode", "inference")  # inference | meta_train | meta_test | meta_full


    dm = ProteinDataModule(**cfg.dataset)
    device_str = cfg.trainer.accelerator if cfg.trainer.accelerator != "cpu" else "cpu"
    if dm.device is None:
        dm.device = device_str


    fit_loader = None
    test_loader = None

    if mode in ("meta_train", "meta_full"):
        dm.setup(stage="fit")
        # Fit on proteins the members were not trained on: their scores on their own
        # training split are overconfident.
        meta_split = cfg.get("meta_split", "val")
        if meta_split not in ("val", "train"):
            raise ValueError(f"meta_split must be 'val' or 'train', got {meta_split!r}.")
        fit_loader = dm.val_dataloader() if meta_split == "val" else dm.train_dataloader()
        if fit_loader is None:
            raise RuntimeError(f"No {meta_split} dataloader available for meta mode.")

    if mode in ("inference", "meta_test", "meta_full"):
        dm.setup(stage="test")
        if hasattr(dm, "test_dataloader"):
            test_loader = dm.test_dataloader()
        else:
            test_loader = dm.get_test_loader()
        if test_loader is None:
            raise RuntimeError("No test_dataloader available for inference/meta_test mode.")


    logger.info("Instantiating ensemble model: %s", cfg.ensemble._target_)
    ensemble = instantiate(cfg.ensemble)  # _target_: EnsembleModel

    if isinstance(ensemble.combiner, MetaLearnerCombiner) and cfg.ensemble.get("label_space") is None:
        # The meta-learner is fit on, and predicts, the dataset's label order.
        ensemble.label_space = GlobalFixedLabelSpace(dm.mgr.go_terms_to_ids, unknown_label_policy="drop")
        logger.info("Using the dataset label map (%d terms) as the label space.", ensemble.label_space.num_labels)

    device = torch.device(device_str)
    ensemble.to(device)
    ensemble.eval()

    # ------------------------------------------------------------------
    # Helper: meta-train (collect + fit + save)
    # ------------------------------------------------------------------
    def run_meta_train():
        combiner = getattr(ensemble, "combiner", None)
        if combiner is None:
            raise RuntimeError("EnsembleModel has no 'combiner' attribute.")

        if not hasattr(combiner, "fit"):
            raise RuntimeError(
                "Combiner is not a MetaLearnerCombiner (no .fit method). "
                "Use a MetaLearnerCombiner in cfg.ensemble.combiner for meta_train/meta_full."
            )

        logger.info("Collecting member scores and labels for meta-learning ...")
        member_scores_full, labels_full = ensemble.collect_scores_(
            dataloader=fit_loader,
            device=device,
            go_input=None,  # hook for BatchGOInput if needed
        )

        logger.info("Fitting MetaLearnerCombiner.meta_estimator ...")
        combiner.fit(member_scores_full, labels_full)

        # Save meta_estimator
        save_dir = run_dir / "meta_learner"
        save_dir.mkdir(parents=True, exist_ok=True)
        meta_path = save_dir / "meta_estimator.pkl"

        logger.info(f"Saving trained meta_estimator to {meta_path}")
        try:
            import joblib
            joblib.dump(combiner.meta_estimator, meta_path)
        except ImportError:
            import pickle
            with open(meta_path, "wb") as f:
                pickle.dump(combiner.meta_estimator, f)

        return meta_path

    def build_inference_loader() -> DataLoader:
        """
        For mode == 'inference' only.
        Uses cfg.inference.{source,fasta_path,batch_size,num_workers}.
        """
        inf_cfg = getattr(cfg, "inference", {})
        source = inf_cfg.get("source", "dataset")

        if source == "dataset":
            if test_loader is None:
                raise RuntimeError("No test_dataloader available for dataset-based inference.")
            logger.info("Inference source='dataset': using test split from ProteinDataModule.")
            return test_loader

        if source == "fasta":
            fasta_path = Path(inf_cfg.get("fasta_path", ""))
            if not fasta_path.is_file():
                raise FileNotFoundError(
                    f"inference.source='fasta' but fasta_path is invalid: {fasta_path}"
                )
            batch_size = int(inf_cfg.get("batch_size", 16))
            num_workers = int(inf_cfg.get("num_workers", 4))
            logger.info("Inference source='fasta': loading queries from %s", fasta_path)

            records: List[ProteinRecord] = [
                ProteinRecord(uid=uid, sequence=seq)
                for uid, seq in ProteinDataset.load_sequences(str(fasta_path)).items()
            ]
            logger.info("Loaded %d query proteins from FASTA.", len(records))

            seq_ds = SequenceDataset(
                records=records,
                device=device_str,
                external_sequences=None,
            )
            loader = DataLoader(
                seq_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=seq_ds.collate_fn,
            )
            logger.info("Created FASTA inference DataLoader with %d batches.", len(loader))
            return loader

        raise ValueError(f"Unknown inference.source='{source}', expected 'dataset' or 'fasta'.")

    # ------------------------------------------------------------------
    # Helper: INFERENCE (dataset or FASTA) with current combiner
    # ------------------------------------------------------------------
    def run_inference(current_run_dir: Path, prefix: str = "ensemble"):
        """
        Uses:
          - dataset-based test_loader (for meta_* modes and inference+dataset)
          - or FASTA-based loader (for inference+fasta).
        """
        inf_cfg = getattr(cfg, "inference", {})
        source = inf_cfg.get("source", "dataset")

        if mode == "inference":
            loader = build_inference_loader()
        else:
            # meta modes always use dataset-based test_loader
            if test_loader is None:
                raise RuntimeError("test_loader is None in run_inference() for meta mode.")
            loader = test_loader

        logger.info("Running ensemble inference (mode=%s, source=%s, prefix=%s) ...",
                    mode, source, prefix)

        triples = ensemble.predict_loader(
            loader,
            go_input=None,
            device=device,
        )

        # Handle output directory similar to train.py
        output_dir_cfg = cfg.get("output_dir")
        if output_dir_cfg:
            output_root = output_dir_cfg
        else:
            # Default to run_dir/predictions
            output_root = current_run_dir / "predictions"
        
        output_dir = Path(output_root)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(
            {
                "protein_id": [t.protein_id for t in triples],
                "go_term_id": [t.go_term_id for t in triples],
                "score": [t.score for t in triples],
            }
        )

        # Generate filename with incremental numbering if file exists
        aspect = cfg.dataset.get("aspect", "MFO")
        model_name = cfg.get("exp_name", "ensemble")
        base_filename = f"predictions_{aspect}_{model_name}.csv"
        output_path = output_dir / base_filename
        
        if output_path.exists():
            counter = 1
            while output_path.exists():
                output_path = output_dir / f"predictions_{aspect}_{model_name}_{counter}.csv"
                counter += 1

        logger.info(f"Saving predictions to {output_path} ...")
        df.to_csv(output_path, index=False)

        logger.info("Predictions (%s) saved to %s", prefix, output_path)

    # ------------------------------------------------------------------
    # Mode dispatch
    # ------------------------------------------------------------------

    if mode == "meta_train":
        _ = run_meta_train()
        logger.info("Meta-train done.")
        return

    if mode == "meta_test":
        combiner = getattr(ensemble, "combiner", None)
        if combiner is None:
            raise RuntimeError("EnsembleModel has no 'combiner' attribute in meta_test mode.")

        meta_path = getattr(cfg, "meta_estimator_path", None)
        if meta_path is None:
            raise RuntimeError("meta_estimator_path must be set in cfg for meta_test mode.")

        logger.info("Loading meta_estimator from %s", meta_path)
        import joblib
        combiner.meta_estimator = joblib.load(meta_path)

        run_inference(run_dir, prefix="meta")
        logger.info("Meta-test done.")
        return

    if mode == "meta_full":
        # meta-train on train split (fit + save)
        meta_path = run_meta_train()

        # reload meta_estimator from the same file (to mimic pure meta_test behavior)
        combiner = ensemble.combiner
        logger.info("Reloading meta_estimator from %s for meta_full test phase", meta_path)
        import joblib
        combiner.meta_estimator = joblib.load(meta_path)

        # run inference on test split using the trained meta-learner
        run_inference(run_dir, prefix="meta")
        logger.info("Meta full (train + test) done.")
        return

    if mode == "inference":
        run_inference(run_dir, prefix="ensemble")
        logger.info("Standard ensemble inference done.")
        return

    raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
