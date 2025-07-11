from abc import ABC, abstractmethod
from hydra.utils import instantiate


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