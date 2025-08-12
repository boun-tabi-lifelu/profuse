import hydra
import logging
from omegaconf import DictConfig
from profuse.models.base_model import BaseModel
from profuse.models.lightning_module import BaseLightningModule
from profuse.models.losses.base import BaseObjective
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.logger import BaseLogger
from profuse.callback import BaseCallback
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
                      logger=trainer_logger)
    
    if trainer.checkpoint_callback.dirpath is not None:
        logger.info(f"Saving go_terms_to_ids.json to {trainer.checkpoint_callback.dirpath}")
        output_dir = Path(trainer.checkpoint_callback.dirpath)
        output_dir.mkdir(parents=True, exist_ok=True)
        loader.save_go_terms_to_ids(output_dir / "go_terms_to_ids.json")

    trainer_logger.log_hyperparams(cfg)
    logger.info("Starting training")
    trainer.fit(lightning_module, loader)


if __name__ == "__main__":
    main()