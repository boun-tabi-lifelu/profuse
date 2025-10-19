import hydra
import logging
import copy
import json
from omegaconf import DictConfig
from profuse.models.base_model import BaseModel
from profuse.models.lightning_module import BaseLightningModule
from profuse.models.losses.base import BaseObjective
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.logger import BaseLogger
from profuse.callback import BaseCallback
from profuse.evaluation.utils import save_predictions_to_csv
from pytorch_lightning import Trainer
from pathlib import Path
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# @hydra.main(config_path="conf/model", config_name="default_model.yaml")
@hydra.main(config_path="conf", config_name="config", version_base="1.1")
def main(cfg: DictConfig):
    logger.info("Hydra config:\n", cfg)

    lightning_module = BaseLightningModule(cfg) # model, objective)
    logger.info("Lightning module initialized", lightning_module)
    # Relative path not working
    # path = "/Users/curiousspeck/profuse/data/cafa5" # "data/cafa5"
    # loader = ProteinDataModule( 
    #     path=path, format="cafa5", aspect="MFO", dataset_type="sequence", batch_size=16, num_workers=4, report_stats=True, device=cfg.trainer.accelerator)
    logger.info("Loading dataset", cfg.dataset)
    loader = ProteinDataModule(**cfg.dataset)
    if loader.device is None:
        loader.device = cfg.trainer.accelerator
    # is setup needed? 
    # loader.setup()
    callbacks = [BaseCallback.from_config(callback) for callback in cfg.callbacks]
    trainer_logger = BaseLogger.from_config(cfg.logger)

    trainer = Trainer(**cfg.trainer,
        callbacks=callbacks,
        logger=trainer_logger,
        # limit_train_batches=3,    #  only 10 training batches
        # limit_val_batches=3,       # only 10 validation batches
        # limit_test_batches=10,      # only 10 test batches
    )

    trainer_logger.log_hyperparams(cfg)
    logger.info("Starting training")
    trainer.fit(lightning_module, loader)

    if cfg.get("test"):
        logger.info("Starting testing!")
        # resolve best checkpoint (or use provided)
        ckpt_path = cfg.get("ckpt_path") or trainer.checkpoint_callback.best_model_path or None
        if ckpt_path is None or ckpt_path == "":
            logger.warning("No best checkpoint found; using current weights for prediction.")
            ckpt_path = None

        loader.setup(stage="test")

        dataloader = loader.test_dataloader() if hasattr(loader, "test_dataloader") else loader.get_test_loader()
        predictions = trainer.predict(model=lightning_module, dataloaders=dataloader, ckpt_path=ckpt_path)

        output_dir = Path(trainer.checkpoint_callback.dirpath or ".")
        csv_path = save_predictions_to_csv(predictions, output_dir, loader.mgr.go_terms_to_ids)
        logger.info(f"Predictions saved to {csv_path}")

if __name__ == "__main__":
    main()