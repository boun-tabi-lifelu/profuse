from profuse.data.io.loader_registry import register_loader
from profuse.data.io.cafa import load_cafa5, load_cafa6, load_cafa, load_cafa_auto, load_cafa_files
from profuse.data.io.pdbch import load_pdbch
from profuse.data.io.blastknn import load_blastknn
from profuse.data.dataset import ProteinDataset

@register_loader("cafa5")
def _load_cafa5(path: str) -> ProteinDataset:
    return load_cafa5(path)

@register_loader("cafa6")
def _load_cafa6(path: str) -> ProteinDataset:
    return load_cafa6(path)

@register_loader("cafa_auto")
def _load_cafa_auto(path: str) -> ProteinDataset:
    return load_cafa_auto(path)

@register_loader("cafa")
def _load_cafa(path: str) -> ProteinDataset:
    return load_cafa(path)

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