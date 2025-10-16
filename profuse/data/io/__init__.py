from profuse.data.io.loader_registry import register_loader
from profuse.data.io.cafa5 import load_cafa5
from profuse.data.io.pdbch import load_pdbch
from profuse.data.io.blastknn import load_blastknn
from profuse.data.dataset import ProteinDataset

@register_loader("cafa5")
def _load_cafa5(path: str) -> ProteinDataset:
    return load_cafa5(path)

@register_loader("pdbch")
def _load_pdbch(path: str) -> ProteinDataset:
    return load_pdbch(path)

@register_loader("blastknn")
def _load_blastknn(path: str) -> ProteinDataset:
    return load_blastknn(path, split="both")

@register_loader("blastknn_training")
def _load_blastknn_training(path: str) -> ProteinDataset:
    return load_blastknn(path, split="training")

@register_loader("blastknn_validation")
def _load_blastknn_validation(path: str) -> ProteinDataset:
    return load_blastknn(path, split="validation")