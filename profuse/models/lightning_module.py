import dataclasses

import pytorch_lightning as pl
import torch
import os
from .base_model import BaseModel
from .losses.base import BaseObjective
from .metrics.fmax import MultilabelFmax
from .metrics.smin import MultilabelSmin
from .utils import load_torch_checkpoint
from profuse.models.schema.inputs import BatchProteinInput
from omegaconf import DictConfig
from omegaconf import OmegaConf
from typing import Optional
from hydra.utils import instantiate
from pathlib import Path
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
import logging
from torchmetrics.classification import MultilabelAveragePrecision

# set logging level to INFO
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseLightningModule(pl.LightningModule):
    """Base class for all lightning modules."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        logger.info("Initializing LightningModule")
        logger.info(f"Config: {cfg}")
        
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg

        self.model = BaseModel.from_config(cfg.model)
        self.objective = BaseObjective.from_config(cfg.objective)
        num_labels = self._resolve_num_labels(cfg)
        self.val_fmax = MultilabelFmax(num_labels=num_labels)
        self.val_smin = MultilabelSmin(num_labels=num_labels)
        self.val_aupr_macro = MultilabelAveragePrecision(
            num_labels=num_labels,
            average="macro",
        )
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))

    @staticmethod
    def _resolve_num_labels(cfg: DictConfig) -> int:
        objective_classes = cfg.get("objective", {}).get("num_classes")
        if objective_classes is not None:
            return int(objective_classes)

        heads = cfg.get("model", {}).get("heads", [])
        for head in heads:
            output_dim = head.get("output_dim")
            if output_dim is not None:
                return int(output_dim)

        raise ValueError(
            "Could not infer number of labels from cfg.objective.num_classes "
            "or cfg.model.heads[*].output_dim"
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if isinstance(batch, BatchProteinInput):
            # Create a NEW instance (avoid in-place mutation / mixed references)
            structures = batch.structures
            labels = batch.labels
            features = batch.features
            non_blocking = getattr(self.trainer, "training", False) and str(device).startswith("cuda")

            if hasattr(structures, "to"):
                # Some PyG versions lose ._batch during .to(); preserve it.
                _batch_bak = getattr(structures, "batch", None)
                structures = structures.to(device)
                if getattr(structures, "batch", None) is None and _batch_bak is not None:
                    structures.batch = _batch_bak.to(device)

            if isinstance(labels, torch.Tensor):
                labels = labels.to(device, non_blocking=non_blocking)

            if isinstance(features, dict):
                features = {
                    k: (
                        v.to(device, non_blocking=non_blocking)
                        if isinstance(v, torch.Tensor)
                        else (v.to(device) if hasattr(v, "to") else v)
                    )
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

    def _model_regularization_loss(self) -> torch.Tensor:
        regularizers = [
            module.last_norm_regularization
            for module in self.model.modules()
            if hasattr(module, "last_norm_regularization")
            and isinstance(module.last_norm_regularization, torch.Tensor)
        ]
        if not regularizers:
            return torch.zeros((), device=self.device)
        return torch.stack([reg.to(self.device) for reg in regularizers]).sum()
    
    def training_step(self, batch: BatchProteinInput, batch_idx):
        # x, y = batch.sequences, batch.labels
        outputs = self(batch)
        loss = self.objective(outputs.logits, batch.labels)
        reg_loss = self._model_regularization_loss()
        loss = loss + reg_loss
        batch_size = len(batch.protein_ids) if batch.protein_ids else 1
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=batch_size)
        if reg_loss.detach().abs() > 0:
            self.log(
                "train_norm_reg_loss",
                reg_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=batch_size,
            )
        return loss
    
    def validation_step(self, batch: BatchProteinInput, batch_idx):
        # x, y = batch.sequences, batch.labels
        outputs = self(batch)
        loss = self.objective(outputs.logits, batch.labels)
        self.val_fmax.update(outputs.logits, batch.labels)
        self.val_smin.update(outputs.logits, batch.labels)
        self.val_aupr_macro.update(outputs.logits, batch.labels.int())
        batch_size = len(batch.protein_ids) if batch.protein_ids else 1
        self.log("val_loss", loss, prog_bar=True, logger=True, batch_size=batch_size)
        return loss

    def on_validation_epoch_end(self):
        if not self.val_fmax.preds:
            return

        fmax = self.val_fmax.compute()
        smin = self.val_smin.compute()
        aupr_macro = self.val_aupr_macro.compute()

        self.log("val_fmax", fmax, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_fmax_loss", 1.0 - fmax, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_smin", smin, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_smin_loss", smin, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_aupr_macro", aupr_macro, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_aupr_macro_loss", 1.0 - aupr_macro, prog_bar=True, logger=True, sync_dist=True)

        self.val_fmax.reset()
        self.val_smin.reset()
        self.val_aupr_macro.reset()
    
    def test_step(self, batch: BatchProteinInput, batch_idx):
        # x, y = batch.sequences, batch.labels
        outputs = self(batch)
        loss = self.objective(outputs.logits, batch.labels)
        batch_size = len(batch.protein_ids) if batch.protein_ids else 1
        self.log("test_loss", loss, batch_size=batch_size)
        return loss

    def predict_step(self, batch: BatchProteinInput, batch_idx):
        # TODO: add go_input to predict_step
        return self(batch)

    def configure_optimizers(self):  # sourcery skip: extract-method
        logger.info("Instantiating optimiser...")
        optimizer = instantiate(self.cfg.optimizer)["optimizer"]
        logger.info(optimizer)

        decay_params = []
        no_decay_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if (
                name.endswith(".bias")
                or "norm" in name.lower()
                or "layernorm" in name.lower()
                or "layer_norm" in name.lower()
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        optimizer = optimizer(param_groups)
        # optimizer = optimizer(self.parameters())

        scheduler_cfg = self.cfg.get("scheduler")
        has_scheduler = (
            scheduler_cfg is not None
            and (not isinstance(scheduler_cfg, DictConfig) or scheduler_cfg.get("scheduler") is not None)
        )

        if has_scheduler:
            logger.info("Instantiating scheduler...")
            scheduler = instantiate(
                scheduler_cfg, optimizer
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
            resolved_cfg = OmegaConf.create(
                OmegaConf.to_container(self.cfg, resolve=True)
            )
            OmegaConf.save(resolved_cfg, out_dir / "config.yaml")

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
        checkpoint = load_torch_checkpoint(ckpt_path, map_location=map_location)
        module.load_state_dict(checkpoint["state_dict"])
        module.cfg = cfg

        # Log the effective feature_key for debugging
        model = getattr(module, 'model', None)
        encoder = getattr(model, 'protein_encoder', None) if model else None
        if hasattr(encoder, 'feature_key'):
            logger.info(
                "Loaded LightningModule expects protein_encoder.feature_key='%s'",
                encoder.feature_key,
            )

        return module
    
    def on_after_backward(self):
        for name, p in self.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                print(f"[BAD GRAD] {name}", flush=True)
                raise RuntimeError(f"NaN/Inf gradient in {name}")

    def on_before_optimizer_step(self, optimizer):
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)

        for name, p in self.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                print(f"[BAD GRAD BEFORE STEP] {name}", flush=True)
                raise RuntimeError(f"NaN/Inf gradient before optimizer step in {name}")

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        optimizer_closure()

        bad = False
        for name, p in self.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                print(f"[SKIP STEP] bad grad in {name}", flush=True)
                bad = True

        if bad:
            optimizer.zero_grad(set_to_none=True)
            return

        torch.nn.utils.clip_grad_norm_(self.parameters(), 0.1)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)