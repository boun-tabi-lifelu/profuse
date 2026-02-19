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
from pathlib import Path
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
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

#     def transfer_batch_to_device(self, batch, device, dataloader_idx):
#         """Move BatchProteinInput (a plain dataclass) to the target device.

#         Lightning can't auto-transfer custom dataclass fields, so we handle
#         the PyG Batch in .structures and the label tensor explicitly.
#         """
#         if isinstance(batch, BatchProteinInput):
#             # Move PyG Batch (structures) to device
#             if batch.structures is not None:
#                 from torch_geometric.data import Batch as PyGBatch
#                 if isinstance(batch.structures, PyGBatch):
#                     batch.structures = batch.structures.to(device)
#             # Move labels tensor to device
#             if batch.labels is not None and isinstance(batch.labels, torch.Tensor):
#                 batch.labels = batch.labels.to(device)
#             # Move any feature tensors to device
#             if isinstance(batch.features, dict):
#                 for k, v in batch.features.items():
#                     if isinstance(v, torch.Tensor):
#                         batch.features[k] = v.to(device)
#             return batch
#         return super().transfer_batch_to_device(batch, device, dataloader_idx)

#     import dataclasses
# import torch

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if isinstance(batch, BatchProteinInput):
            # Create a NEW instance (avoid in-place mutation / mixed references)
            structures = batch.structures
            labels = batch.labels
            features = batch.features

            if hasattr(structures, "to"):
                structures = structures.to(device)

            if isinstance(labels, torch.Tensor):
                labels = labels.to(device)

            if isinstance(features, dict):
                features = {
                    k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in features.items()
                }

            return dataclasses.replace(
                batch,
                structures=structures,
                labels=labels,
                features=features,
            )

        # If your dataloader sometimes returns a PyG Batch directly:
        if hasattr(batch, "to"):
            try:
                return batch.to(device)
            except Exception:
                pass

        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    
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

            ckpt_cb = next((c for c in self.trainer.callbacks if isinstance(c, ModelCheckpoint)), None)
            # Fallbacks in case ModelCheckpoint is not found
            base_dir = Path(ckpt_cb.dirpath) if (ckpt_cb and ckpt_cb.dirpath) else Path(self.trainer.default_root_dir)
            out_dir = base_dir 
            out_dir.mkdir(parents=True, exist_ok=True)  
            OmegaConf.save(self.cfg, out_dir / "config.yaml")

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
        checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        module.load_state_dict(checkpoint["state_dict"])
        module.cfg = cfg
        return module