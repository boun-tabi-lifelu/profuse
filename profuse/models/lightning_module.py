import pytorch_lightning as pl
import torch
import os
from .base_model import BaseModel
from .losses.base import BaseObjective
from profuse.models.schema.inputs import BatchProteinInput
from omegaconf import DictConfig
from omegaconf import OmegaConf
from typing import Optional
from hydra.utils import instantiate

import logging

# set logging level to INFO
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseLightningModule(pl.LightningModule):
    """Base class for all lightning modules."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        logger.info("Initializing LightningModule")
        logger.info(f"Config: {cfg}")
        self.cfg = cfg
        self.model = BaseModel.from_config(cfg.model)
        self.objective = BaseObjective.from_config(cfg.objective)
        self.save_hyperparameters(cfg)
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch: BatchProteinInput, batch_idx):
        # x, y = batch.sequences, batch.labels
        outputs = self(batch)
        loss = self.objective(outputs.logits, batch.labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss
    
    def validation_step(self, batch: BatchProteinInput, batch_idx):
        # x, y = batch.sequences, batch.labels
        outputs = self(batch)
        loss = self.objective(outputs.logits, batch.labels)
        self.log("val_loss", loss, prog_bar=True, logger=True)
        return loss
    
    def test_step(self, batch: BatchProteinInput, batch_idx):
        # x, y = batch.sequences, batch.labels
        outputs = self(batch)
        loss = self.objective(outputs.logits, batch.labels)
        self.log("test_loss", loss)
        return loss

    def predict_step(self, batch: BatchProteinInput, batch_idx):
        # TODO: add go_input to predict_step
        return self(batch)

    def configure_optimizers(self):  # sourcery skip: extract-method
        logger.info("Instantiating optimiser...")
        optimizer = instantiate(self.cfg.optimizer)["optimizer"]
        logger.info(optimizer)
        optimizer = optimizer(self.parameters())

        if self.cfg.get("scheduler"):
            logger.info("Instantiating scheduler...")
            scheduler = instantiate(
                self.cfg.scheduler, optimizer
            )
            scheduler = OmegaConf.to_container(scheduler)
            scheduler["scheduler"] = scheduler["scheduler"](
                optimizer=optimizer
            )
            optimizer_config = {
                "optimizer": optimizer,
                "lr_scheduler": scheduler,
            }
            logger.info(f"Optimiser configuration: {optimizer_config}")
            return optimizer_config
        return optimizer
    
    def get_config(self):
        return self.model.get_config()
    
    def save(self, path: str):
        self.model.save(path)
    
    def load(self, path: str):
        self.model.load(path)
    
    def on_save_checkpoint(self, checkpoint):
        """Save config.yaml next to the .ckpt file (once per run)."""
        if hasattr(self, "cfg"):
            logger.info("Saving config")
            logger.info(f"Config: {self.cfg}")
            save_dir = self.trainer.checkpoint_callback.dirpath
            config_path = os.path.join(save_dir, "config.yaml")
            if not os.path.exists(config_path):
                OmegaConf.save(self.cfg, config_path)

    @classmethod
    def load_from_dir(
        cls,
        load_dir: str,
        ckpt_file: Optional[str] = None,
        map_location: str = "cpu",
    ) -> "BaseLightningModule":
        """
        Load LightningModule from directory with config.yaml and checkpoint.
        """
        logger.info("Loading LightningModule from directory")
        logger.info(f"Load directory: {load_dir}")
        config_path = os.path.join(load_dir, "config.yaml")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Missing config.yaml in {load_dir}")
        cfg = OmegaConf.load(config_path)

        if ckpt_file is None:
            ckpt_files = [f for f in os.listdir(load_dir) if f.endswith(".ckpt")]
            if not ckpt_files:
                raise FileNotFoundError(f"No .ckpt file found in {load_dir}")
            ckpt_file = sorted(ckpt_files)[-1]  # most recent

        ckpt_path = os.path.join(load_dir, ckpt_file)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

        logger.info("Loading checkpoint")
        logger.info(f"Checkpoint path: {ckpt_path}")
        logger.info(f"Map location: {map_location}")

        module = cls(cfg)
        checkpoint = torch.load(ckpt_path, map_location=map_location)
        module.load_state_dict(checkpoint["state_dict"])
        module.cfg = cfg
        return module