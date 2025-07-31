"""Sequence-based protein encoders."""

from .esm import ESMProteinEncoder, ESMArchitecture
from .interprot import InterProtProteinEncoder, InterProtArchitecture
from .interplm import InterPLMEncoder, InterPLMArchitecture

__all__ = [
    "ESMProteinEncoder",
    "ESMArchitecture", 
    "InterProtProteinEncoder",
    "InterProtArchitecture",
    "InterPLMEncoder",
    "InterPLMArchitecture",
]
