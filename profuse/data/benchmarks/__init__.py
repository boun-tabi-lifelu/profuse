# profuse/data/benchmarks/__init__.py
from .registry import benchmark_registry, BenchmarkSpec

try:
    from .downloader import BenchmarkDownloader
except ModuleNotFoundError:
    BenchmarkDownloader = None  # type: ignore[assignment]

# Trigger builtin benchmark registration (side effect)
from . import builtin  # noqa: F401
