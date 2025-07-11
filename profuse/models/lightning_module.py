import pytorch_lightning as pl
import torch
from .base_model import BaseModel
from .losses.base import BaseObjective
from profuse.models.schema.inputs import BatchProteinInput

class BaseLightningModule(pl.LightningModule):
    """Base class for all lightning modules."""

    def __init__(self, model: BaseModel, objective: BaseObjective):
        super().__init__()
        self.model = model
        self.objective = objective
        self.save_hyperparameters(model, objective)
    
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

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
    
    def get_config(self):
        return self.model.get_config()
    
    def save(self, path: str):
        self.model.save(path)
    
    def load(self, path: str):
        self.model.load(path)