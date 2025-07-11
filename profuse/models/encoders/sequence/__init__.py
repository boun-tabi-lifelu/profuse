"""Sequence-based protein encoders."""

from .esm import ESMProteinEncoder, ESMArchitecture
from .interprot import InterProtProteinEncoder, InterProtArchitecture
from .interplm import InterPLMProteinEncoder, InterPLMArchitecture

__all__ = [
    "ESMProteinEncoder",
    "ESMArchitecture", 
    "InterProtProteinEncoder",
    "InterProtArchitecture",
    "InterPLMProteinEncoder",
    "InterPLMArchitecture",
]
