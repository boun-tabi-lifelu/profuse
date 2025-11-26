# profuse/ensemble_eval.py

import hydra
import logging
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import torch

from profuse.data.modules.datamodule import ProteinDataModule
from profuse.evaluation.utils import save_predictions_to_csv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@hydra.main(config_path="conf", config_name="ensemble", version_base="1.1")
def main(cfg: DictConfig):
    run_dir = Path(HydraConfig.get().run.dir)
    logger.info(f"Hydra run dir: {run_dir}")
    logger.info("Hydra config:\n %s", OmegaConf.to_yaml(cfg))

    # --- Data ---
    logger.info("Loading dataset with config: %s", cfg.dataset)
    dm = ProteinDataModule(**cfg.dataset)
    if dm.device is None:
        dm.device = cfg.trainer.accelerator

    dm.setup(stage="test")
    dataloader = (
        dm.test_dataloader()
        if hasattr(dm, "test_dataloader")
        else dm.get_test_loader()
    )
    if dataloader is None:
        logger.error("No test dataloader available; aborting.")
        return

    # --- Ensemble model (inference only) ---
    logger.info("Instantiating ensemble model: %s", cfg.ensemble._target_)
    ensemble = instantiate(cfg.ensemble)  # _target_: EnsembleModel
    device = cfg.trainer.accelerator if cfg.trainer.accelerator != "cpu" else "cpu"
    device = torch.device(device)
    ensemble.to(device)
    ensemble.eval()

    # --- Inference loop ---
    all_outputs = []
    with torch.no_grad():
        for batch in dataloader:
            # depending on your BatchProteinInput, you might have:
            # batch = batch.to(device)
            if hasattr(batch, "to"):
                batch = batch.to(device)

            out = ensemble(batch)  # should be BatchAnnotationOutput or similar
            all_outputs.append(out)

    # --- Save predictions (reuse your existing util) ---
    output_dir = run_dir / "ensemble_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_predictions_to_csv(
        all_outputs,
        output_dir,
        dm.mgr.go_terms_to_ids,
    )
    logger.info(f"Ensemble predictions saved to {csv_path}")


if __name__ == "__main__":
    main()
