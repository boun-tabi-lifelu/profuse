# profuse/data/benchmarks/__init__.py
from .registry import benchmark_registry, BenchmarkSpec
from .downloader import BenchmarkDownloader

# Trigger builtin benchmark registration (side effect)
from . import builtin  # noqa: F401
