from abc import ABC, abstractmethod
from hydra.utils import instantiate

class BaseLogger(ABC):
    @abstractmethod
    def log(self, message: str):
        pass

    @classmethod
    def from_config(cls, config):
        return instantiate(config)