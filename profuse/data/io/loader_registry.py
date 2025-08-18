# profuse/io/registry.py
from typing import Callable, Dict
from profuse.data.dataset import ProteinDataset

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
