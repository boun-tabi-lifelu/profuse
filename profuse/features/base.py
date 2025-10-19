from typing import List, Literal
import torch.nn as nn
from profuse.models.schema.inputs import BatchProteinInput


class BaseFeaturizer(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        raise NotImplementedError