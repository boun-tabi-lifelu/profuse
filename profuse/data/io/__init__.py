from profuse.data.io.loader_registry import register_loader
from profuse.data.io.cafa5 import load_cafa5
from profuse.data.io.pdbch import load_pdbch
from profuse.data.dataset import ProteinDataset

@register_loader("cafa5")
def _load_cafa5(path: str) -> ProteinDataset:
    return load_cafa5(path)

@register_loader("pdbch")
def _load_pdbch(path: str) -> ProteinDataset:
    return load_pdbch(path)