from typing import List, Literal
import torch
import torch.nn as nn
from profuse.models.schema.inputs import BatchProteinInput


class BaseFeaturizer(nn.Module):
    """Base class for all featurizers.

    Registers a zero-element buffer so that ``self.device`` always reflects
    the device the parent model lives on.  When Lightning (or plain
    ``.to(device)``) moves the model, the buffer—and therefore
    ``self.device``—follows automatically.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("_device_indicator", torch.empty(0), persistent=False)

    @property
    def device(self) -> torch.device:
        return self._device_indicator.device

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        raise NotImplementedError