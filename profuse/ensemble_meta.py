# profuse/ensemble_meta_fit.py

import hydra
import logging
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from profuse.data.modules.datamodule import ProteinDataModule
from profuse.models.ensemble.meta_utils import collect_meta_training_data

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@hydra.main(config_path="conf", config_name="train", version_base="1.1")
def main(cfg: DictConfig):
    run_dir = Path(HydraConfig.get().run.dir)
    logger.info(f"Hydra run dir: {run_dir}")
    logger.info("Hydra config:\n%s", OmegaConf.to_yaml(cfg))

    # --- Data ---
    dm = ProteinDataModule(**cfg.dataset)
    if dm.device is None:
        dm.device = cfg.trainer.accelerator

    dm.setup(stage="fit")
    train_loader = dm.train_dataloader()

    # --- Ensemble with MetaLearnerCombiner ---
    logger.info(f"Instantiating ensemble: {cfg.model._target_}")
    ensemble = instantiate(cfg.model)  # EnsembleModel

    device_str = cfg.trainer.accelerator if cfg.trainer.accelerator != "cpu" else "cpu"
    device = torch.device(device_str)
    ensemble.to(device)

    if not hasattr(ensemble, "combiner"):
        raise RuntimeError("EnsembleModel has no 'combiner' attribute.")
    combiner = ensemble.combiner

    if not hasattr(combiner, "fit"):
        raise RuntimeError(
            "Combiner is not a MetaLearnerCombiner (no .fit method). "
            "Check your model config."
        )

    # --- Collect data via the utility function ---
    member_scores_full, labels_full = ensemble.collect_scores_(
        dataloader=train_loader,
        device=device,
        go_input=None,   # hook for BatchGOInput later if needed
    )

    # --- Fit meta-learner ---
    logger.info("Fitting MetaLearnerCombiner.meta_estimator ...")
    combiner.fit(member_scores_full, labels_full)

    # --- Save meta_estimator ---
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

    logger.info("Done. You can now reuse this ensemble config for inference.")


if __name__ == "__main__":
    main()
