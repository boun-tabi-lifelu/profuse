# import hydra
# from omegaconf import DictConfig
# from pytorch_lightning import Trainer
# from hydra.utils import instantiate

# @hydra.main(config_path="../config", config_name="config", version_base="1.3")
# def main(cfg: DictConfig):
#     # Instantiate LightningModule (which contains the model)
#     lit_module = instantiate(cfg.model)

#     # Instantiate data module if using Lightning's DataModule pattern
#     datamodule = instantiate(cfg.datamodule)

#     # Instantiate trainer and train
#     trainer = Trainer(**cfg.trainer)
#     trainer.fit(lit_module, datamodule=datamodule)

# if __name__ == "__main__":
#     main()

import hydra
import logging
from omegaconf import DictConfig
from profuse.models.base_model import BaseModel
from profuse.models.lightning_module import BaseLightningModule
from profuse.models.losses.base import BaseObjective
from profuse.models.losses.classification import BinaryCrossEntropyLoss
from profuse.data.dataloader import ProteinDataLoader
from profuse.logger import BaseLogger
from profuse.callback import BaseCallback
from pytorch_lightning import Trainer
from hydra.utils import instantiate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# @hydra.main(config_path="conf/model", config_name="default_model.yaml")
@hydra.main(config_path="conf", config_name="config", version_base="1.1")
def main(cfg: DictConfig):
    logger.info("Hydra config:\n", cfg)
    # Instantiate model from config
    model = BaseModel.from_config(cfg.model)
    model.to(cfg.trainer.accelerator)
    logger.info("Model initialized", model)
    objective = BaseObjective.from_config(cfg.objective)
    logger.info("Objective initialized", objective)
    # objective = BinaryCrossEntropyLoss(num_classes=cfg.dataset.num_classes)
    lightning_module = BaseLightningModule(model, objective)
    logger.info("Lightning module initialized", lightning_module)
    # Relative path not working
    # path = "/Users/curiousspeck/profuse/data/cafa5" # "data/cafa5"
    # loader = ProteinDataLoader( 
    #     path=path, format="cafa5", aspect="MFO", dataset_type="sequence", batch_size=16, num_workers=4, report_stats=True, device=cfg.trainer.accelerator)
    logger.info("Loading dataset", cfg.dataset)
    loader = ProteinDataLoader(**cfg.dataset)
    if loader.device is None:
        loader.device = cfg.trainer.accelerator
    # is setup needed? 
    # loader.setup()
    logger.info("Callbacks", cfg.callbacks)
    # callbacks = [BaseCallback.from_config(callback) for callback in cfg.callbacks]
    callbacks = [BaseCallback.from_config(callback) for callback in cfg.callbacks]
    trainer_logger = BaseLogger.from_config(cfg.logger)
    #logger = instantiate(cfg.logger)
    #logger = WandbLogger(**cfg.logger)
    print(logger)
    trainer = Trainer(**cfg.trainer, 
                      callbacks=callbacks, 
                      logger=trainer_logger)
    trainer_logger.log_hyperparams(cfg)
    logger.info("Starting training")
    trainer.fit(lightning_module, loader)
    # Instantiate optimizer from config
    # Now you can run training, evaluation, etc.
    print("Model initialized:", model)

if __name__ == "__main__":
    main()