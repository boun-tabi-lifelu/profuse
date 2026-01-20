from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Callable

@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    url: str
    extracted_dir: str
    expected_size: Optional[int] = None  # bytes
    description: str = ""
    format: Optional[str] = None         # e.g., "cafa5", "pdbch", "json"
    loader_fn: Optional[Callable] = None
   

class BenchmarkRegistry:
    def __init__(self) -> None:
        self._reg: Dict[str, BenchmarkSpec] = {}

    def register(self, spec: BenchmarkSpec) -> BenchmarkSpec:
        key = spec.name.lower()
        self._reg[key] = spec
        return spec

    def get(self, name: str) -> BenchmarkSpec:
        key = name.lower()
        if key not in self._reg:
            raise ValueError(f"Unknown benchmark '{name}'. Registered: {list(self._reg)}")
        return self._reg[key]

    def names(self) -> Iterable[str]:
        return list(self._reg)

    def has(self, name: str) -> bool:
        return name in self._reg

benchmark_registry = BenchmarkRegistry()


def register_benchmark(**kwargs):
    """Decorator helper to register a BenchmarkSpec."""
    spec = BenchmarkSpec(**kwargs)
    def _decorator(fn: Callable) -> Callable:
        benchmark_registry.register(spec)
        return fn
    return _decorator
