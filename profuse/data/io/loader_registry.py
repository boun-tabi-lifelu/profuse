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


def _load_dataset(path: str, fmt: str) -> ProteinDataset:
    dataset = ProteinDataset()
    dataset.load(path, format=fmt)
    return dataset


_LOADER_REGISTRY["json"] = lambda path: _load_dataset(path, "json")
_LOADER_REGISTRY["parquet"] = lambda path: _load_dataset(path, "parquet")
_LOADER_REGISTRY["hdf5"] = lambda path: _load_dataset(path, "hdf5")
_LOADER_REGISTRY["lmdb"] = lambda path: _load_dataset(path, "lmdb")
_LOADER_REGISTRY["cafa5"] = load_cafa5
_LOADER_REGISTRY["cafa6"] = load_cafa6
_LOADER_REGISTRY["cafa3"] = load_cafa3
_LOADER_REGISTRY["blast_knn"] = load_blastknn
_LOADER_REGISTRY["pdbch"] = load_pdbch
