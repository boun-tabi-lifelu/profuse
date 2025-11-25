from abc import ABC, abstractmethod
from hydra.utils import instantiate

from pytorch_lightning import Callback
import torch

class BaseCallback(ABC):
    @abstractmethod
    def on_train_start(self, trainer, pl_module):
        pass

    @abstractmethod
    def on_train_end(self, trainer, pl_module):
        pass

    @classmethod
    def from_config(cls, config):
        return instantiate(config)
    

class StopOnNaNCallback(Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs
        if isinstance(loss, dict) and "loss" in loss:
            loss = loss["loss"]
        if isinstance(loss, torch.Tensor) and (torch.isnan(loss) or torch.isinf(loss)):
            print(f"NaN detected at batch {batch_idx}, stopping...")
            trainer.should_stop = True