# profuse/io/registry.py
from typing import Callable, Dict
from profuse.data.dataset import ProteinDataset
from profuse.data.io.cafa import load_cafa5, load_cafa6, load_cafa3
from profuse.data.io.blastknn import load_blastknn
from profuse.data.io.pdbch import load_pdbch
LoaderFn = Callable[[str], ProteinDataset]

_LOADER_REGISTRY: Dict[str, LoaderFn] = {}

def register_loader(name: str):
    def _wrap(fn: LoaderFn) -> LoaderFn:
        _LOADER_REGISTRY[name.lower()] = fn
        return fn
    return _wrap

def get_loader(name: str) -> LoaderFn:
    key = name.lower()
    if key not in _LOADER_REGISTRY:
        raise ValueError(f"Unknown dataset format '{name}'. Registered: {list(_LOADER_REGISTRY)}")
    return _LOADER_REGISTRY[key]


_LOADER_REGISTRY["json"] = lambda path: ProteinDataset.from_json(path)
_LOADER_REGISTRY["parquet"] = lambda path: ProteinDataset.from_parquet(path)
_LOADER_REGISTRY["hdf5"] = lambda path: ProteinDataset.from_hdf5(path)
_LOADER_REGISTRY["lmdb"] = lambda path: ProteinDataset.from_lmdb(path)
_LOADER_REGISTRY["cafa5"] = load_cafa5
_LOADER_REGISTRY["cafa6"] = load_cafa6
_LOADER_REGISTRY["cafa3"] = load_cafa3
_LOADER_REGISTRY["blast_knn"] = load_blastknn
_LOADER_REGISTRY["pdbch"] = load_pdbch
