"""
Benchmark statistics computation and caching system.

This module provides functionality to compute comprehensive statistics for benchmark datasets
and cache them for efficient retrieval.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, List, Any, Iterable, Sequence
from pathlib import Path
from datetime import datetime
import json
import logging

from profuse.data.dataset_manager import ProteinDatasetManager as _ProteinDatasetManagerImpl

logger = logging.getLogger(__name__)


@dataclass
class SplitStats:
    """Statistics for a single split (train/test/val)."""
    name: str
    protein_count: int
    annotation_count: int
    annotations_by_aspect: Dict[str, int] = field(default_factory=dict)
    unique_terms_by_aspect: Dict[str, int] = field(default_factory=dict)
    proteins_by_aspect: Dict[str, int] = field(default_factory=dict)
    proteins_with_structures: int = 0
    avg_annotations_per_protein: float = 0.0


@dataclass
class BenchmarkStats:
    """Comprehensive statistics for a benchmark dataset."""
    name: str
    calculation_timestamp: str
    dataset_format: str
    
    # Overall statistics
    total_proteins: int
    total_annotations: int
    annotations_by_aspect: Dict[str, int] = field(default_factory=dict)
    unique_terms_by_aspect: Dict[str, int] = field(default_factory=dict)
    proteins_by_aspect: Dict[str, int] = field(default_factory=dict)
    
    # Structure statistics
    proteins_with_structures: int = 0
    proteins_sequence_only: int = 0
    structure_percentage: float = 0.0
    
    # Average metrics
    avg_annotations_per_protein: float = 0.0
    
    # Split statistics
    splits: Dict[str, SplitStats] = field(default_factory=dict)

    # Support-threshold variants (for example s10/s50 label spaces)
    support_thresholds: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Sequence/structure similarity manifests and metadata summaries
    similarity_subsets: Dict[str, Any] = field(default_factory=dict)
    
    # File system information
    actual_size_bytes: int = 0
    actual_size_mb: float = 0.0
    file_structure: List[str] = field(default_factory=list)
    key_files: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        # Convert SplitStats objects to dicts
        data['splits'] = {k: asdict(v) for k, v in self.splits.items()}
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BenchmarkStats':
        """Create from dictionary loaded from JSON."""
        # Convert split dicts back to SplitStats objects
        if 'splits' in data and data['splits']:
            data['splits'] = {k: SplitStats(**v) for k, v in data['splits'].items()}
        return cls(**data)


class BenchmarkStatsCache:
    """Manages caching of benchmark statistics."""
    
    def __init__(self, cache_dir: Path):
        """
        Initialize the stats cache.
        
        Args:
            cache_dir: Directory where the cache file will be stored
        """
        self.cache_dir = Path(cache_dir)
        self.cache_file = self.cache_dir / ".benchmark_stats_cache.json"
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()
    
    def _load_cache(self) -> None:
        """Load cache from disk if it exists."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    self._cache = json.load(f)
                logger.debug(f"Loaded stats cache from {self.cache_file}")
            except Exception as e:
                logger.warning(f"Failed to load stats cache: {e}")
                self._cache = {}
        else:
            self._cache = {}
    
    def _save_cache(self) -> None:
        """Save cache to disk."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, 'w') as f:
                json.dump(self._cache, f, indent=2)
            logger.debug(f"Saved stats cache to {self.cache_file}")
        except Exception as e:
            logger.warning(f"Failed to save stats cache: {e}")
    
    def get(self, benchmark_name: str) -> Optional[BenchmarkStats]:
        """
        Get cached statistics for a benchmark.
        
        Args:
            benchmark_name: Name of the benchmark
            
        Returns:
            BenchmarkStats if cached, None otherwise
        """
        if benchmark_name in self._cache:
            try:
                return BenchmarkStats.from_dict(self._cache[benchmark_name])
            except Exception as e:
                logger.warning(f"Failed to deserialize cached stats for {benchmark_name}: {e}")
                return None
        return None
    
    def set(self, benchmark_name: str, stats: BenchmarkStats) -> None:
        """
        Cache statistics for a benchmark.
        
        Args:
            benchmark_name: Name of the benchmark
            stats: Statistics to cache
        """
        self._cache[benchmark_name] = stats.to_dict()
        self._save_cache()
    
    def invalidate(self, benchmark_name: str) -> None:
        """
        Invalidate cached statistics for a benchmark.
        
        Args:
            benchmark_name: Name of the benchmark
        """
        if benchmark_name in self._cache:
            del self._cache[benchmark_name]
            self._save_cache()


def get_directory_size(path: Path) -> int:
    """
    Calculate total size of a directory in bytes.
    
    Args:
        path: Directory path
        
    Returns:
        Total size in bytes
    """
    total_size = 0
    try:
        for item in path.rglob('*'):
            if item.is_file():
                total_size += item.stat().st_size
    except Exception as e:
        logger.warning(f"Error calculating directory size for {path}: {e}")
    return total_size


def get_file_tree(path: Path, max_depth: int = 3, prefix: str = "") -> List[str]:
    """
    Generate a tree-like structure of files and directories.
    
    Args:
        path: Root directory path
        max_depth: Maximum depth to traverse
        prefix: Prefix for indentation (used recursively)
        
    Returns:
        List of formatted file/directory strings
    """
    tree = []
    if not path.exists():
        return tree
    
    try:
        items = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name))
        
        for i, item in enumerate(items):
            is_last = i == len(items) - 1
            current_prefix = "└── " if is_last else "├── "
            next_prefix = "    " if is_last else "│   "
            
            if item.is_dir():
                tree.append(f"{prefix}{current_prefix}{item.name}/")
                if max_depth > 1:
                    subtree = get_file_tree(item, max_depth - 1, prefix + next_prefix)
                    tree.extend(subtree)
            else:
                size = item.stat().st_size
                size_str = _format_size(size)
                tree.append(f"{prefix}{current_prefix}{item.name} ({size_str})")
    except Exception as e:
        logger.warning(f"Error generating file tree for {path}: {e}")
    
    return tree


def _format_size(size_bytes: int) -> str:
    """Format size in bytes to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def _split_stats_from_dict(data: Dict[str, Any]) -> SplitStats:
    """Convert manager-produced split statistics into the cache dataclass."""
    return SplitStats(
        name=data.get("name", ""),
        protein_count=int(data.get("protein_count", 0)),
        annotation_count=int(data.get("annotation_count", 0)),
        annotations_by_aspect=dict(data.get("annotations_by_aspect", {}) or {}),
        unique_terms_by_aspect=dict(data.get("unique_terms_by_aspect", {}) or {}),
        proteins_by_aspect=dict(data.get("proteins_by_aspect", {}) or {}),
        proteins_with_structures=int(data.get("proteins_with_structures", 0)),
        avg_annotations_per_protein=float(data.get("avg_annotations_per_protein", 0.0)),
    )


def _split_stats_dict_from_manager(data: Dict[str, Dict[str, Any]]) -> Dict[str, SplitStats]:
    return {
        split_name: _split_stats_from_dict(split_data)
        for split_name, split_data in data.items()
        if isinstance(split_data, dict)
    }


def compute_subset_split_stats(dataset, subsets_dir: Path) -> Dict[str, SplitStats]:
    """
    Compute per-aspect SplitStats for subset ID files in subsets_dir.

    Picks up files of the form ``<partition>_<suffix>.txt`` (e.g. ``test_lt_40.txt``)
    where partition ∈ {train, val, test}. The base partition files (``train.txt``,
    ``val.txt``, ``test.txt``) are skipped — those are handled by the regular
    split-statistics path.
    """
    if not subsets_dir.exists() or not subsets_dir.is_dir():
        return {}

    base_partitions = {"train", "val", "test"}
    records_by_uid = dataset.records or {}
    if not records_by_uid:
        return {}

    subset_stats: Dict[str, SplitStats] = {}
    for path in sorted(subsets_dir.glob("*.txt")):
        stem = path.stem
        if stem in base_partitions:
            continue
        if not any(stem.startswith(f"{p}_") for p in base_partitions):
            continue

        ids = _ProteinDatasetManagerImpl._read_split_ids_file(path)
        if not ids:
            continue

        filtered = _ProteinDatasetManagerImpl._records_matching_ids(records_by_uid, ids)
        if not filtered:
            continue

        summary = _ProteinDatasetManagerImpl.compute_split_statistics_for_records(
            stem, filtered,
        )
        subset_stats[stem] = _split_stats_from_dict(summary)

    return subset_stats


def _apply_dataset_summary(stats: BenchmarkStats, summary: Dict[str, Any]) -> None:
    """Copy manager-produced dataset summary fields into BenchmarkStats."""
    stats.total_proteins = int(summary.get("total_proteins", 0))
    stats.total_annotations = int(summary.get("total_annotations", 0))
    stats.annotations_by_aspect = dict(summary.get("annotations_by_aspect", {}) or {})
    stats.unique_terms_by_aspect = dict(summary.get("unique_terms_by_aspect", {}) or {})
    stats.proteins_by_aspect = dict(summary.get("proteins_by_aspect", {}) or {})
    stats.proteins_with_structures = int(summary.get("proteins_with_structures", 0))
    stats.proteins_sequence_only = int(summary.get("proteins_sequence_only", 0))
    stats.structure_percentage = float(summary.get("structure_percentage", 0.0))
    stats.avg_annotations_per_protein = float(summary.get("avg_annotations_per_protein", 0.0))


def _with_default_aspects(values: Dict[str, int]) -> Dict[str, int]:
    result = dict(values or {})
    for aspect in ("MFO", "BPO", "CCO"):
        result.setdefault(aspect, 0)
    return result


def compute_benchmark_stats(
    benchmark_name: str,
    dataset_dir: Path,
    dataset_format: str,
    loader_fn: Optional[callable] = None,
    subsets_dir: Optional[Path] = None,
) -> BenchmarkStats:
    """
    Compute comprehensive statistics for a benchmark dataset.
    
    Args:
        benchmark_name: Name of the benchmark
        dataset_dir: Path to the dataset directory
        dataset_format: Format of the dataset (e.g., 'cafa5', 'pdbch', 'json')
        loader_fn: Optional loader function to load the dataset
        
    Returns:
        BenchmarkStats object with computed statistics
    """
    from profuse.data.dataset_manager import ProteinDatasetManager
    
    logger.info(f"Computing statistics for benchmark: {benchmark_name}")
    
    # Initialize statistics
    stats = BenchmarkStats(
        name=benchmark_name,
        calculation_timestamp=datetime.now().isoformat(),
        dataset_format=dataset_format or "unknown",
        total_proteins=0,
        total_annotations=0,
    )
    
    # Compute file system statistics
    stats.actual_size_bytes = get_directory_size(dataset_dir)
    stats.actual_size_mb = stats.actual_size_bytes / (1024 * 1024)
    stats.file_structure = get_file_tree(dataset_dir, max_depth=3)
    
    # Identify key files
    key_patterns = ['train.txt', 'test.txt', 'val.txt', 
                    'train_annotations.tsv', 'val_annotations.tsv','test_annotations.tsv',
                    'dataset.json', 'dataset.parquet', "train_sequences.fasta", "val_sequences.fasta", "test_sequences.fasta", 
                    'go.obo', 'go-basic.obo', 'IA.txt', 'metadata.json']
    stats.key_files = []
    for pattern in key_patterns:
        matches = list(dataset_dir.rglob(pattern))
        if matches:
            stats.key_files.extend([str(m.relative_to(dataset_dir)) for m in matches])
    
    # Try to load dataset and compute statistics. All dataset-derived
    # calculations flow through ProteinDatasetManager so reporting matches the
    # training/data-loading path.
    try:
        manager = ProteinDatasetManager(
            source=str(dataset_dir),
            format=dataset_format,
            dataset_name=benchmark_name,
            download_if_missing=False,
            report_stats=False,
            transform_labels=False
        )
        manager.ensure_ready()
        dataset = manager.dataset
        
        if dataset and dataset.records:
            summary = manager.compute_dataset_statistics()
            if not isinstance(summary, dict):
                summary = _ProteinDatasetManagerImpl.compute_records_statistics(dataset.records)
            _apply_dataset_summary(stats, summary)

            split_summary = manager.compute_all_split_statistics()
            if not isinstance(split_summary, dict):
                split_summary = _ProteinDatasetManagerImpl.compute_split_statistics_from_files(
                    dataset_dir,
                    dataset,
                )
            stats.splits = _split_stats_dict_from_manager(split_summary)

            support_summary = manager.compute_support_threshold_statistics()
            if isinstance(support_summary, dict):
                stats.support_thresholds = support_summary

            similarity_summary = manager.compute_similarity_subset_statistics()
            if (
                isinstance(similarity_summary, dict)
                and any(k != "thresholds" for k in similarity_summary)
            ):
                stats.similarity_subsets = similarity_summary

            if subsets_dir is not None:
                subset_stats = compute_subset_split_stats(dataset, Path(subsets_dir))
                if subset_stats:
                    stats.splits = {**stats.splits, **subset_stats}

    except Exception as e:
        logger.warning(f"Could not load dataset for statistics computation: {e}")
        logger.warning("File system statistics computed, but dataset statistics unavailable")
    
    return stats


def _compute_split_stats(split_name: str, records: Dict) -> SplitStats:
    """Compute statistics for a single split via ProteinDatasetManager."""
    return _split_stats_from_dict(
        _ProteinDatasetManagerImpl.compute_split_statistics_for_records(split_name, records)
    )


def _compute_split_stats_from_files(dataset_dir: Path, dataset) -> Dict[str, SplitStats]:
    """Compute split statistics from train.txt, test.txt, val.txt files via manager helpers."""
    return _split_stats_dict_from_manager(
        _ProteinDatasetManagerImpl.compute_split_statistics_from_files(dataset_dir, dataset)
    )


@dataclass
class PropagatedStats:
    """
    Statistics for GO annotations in a dataset.
    
    While this can be computed for any dataset, it is primarily intended for
    and most meaningful after GO term propagation, as propagation ensures
    complete annotation coverage including all ancestor terms.
    """
    total_annotations: int
    annotations_by_aspect: Dict[str, int]
    unique_terms_by_aspect: Dict[str, int]
    proteins_by_aspect: Dict[str, int]
    avg_annotations_per_protein: float
    split_stats: Dict[str, SplitStats] = field(default_factory=dict)


def compute_propagated_stats(dataset) -> PropagatedStats:
    """
    Compute GO annotation statistics for a dataset.
    
    This function is designed to be called after GO propagation to get
    comprehensive statistics that include both direct and inferred annotations.
    While it works on non-propagated datasets, the statistics are most meaningful
    post-propagation when all ancestor terms are included.
    
    Args:
        dataset: ProteinDataset with GO annotations (ideally propagated)
        
    Returns:
        PropagatedStats object with computed statistics
    """
    summary = _ProteinDatasetManagerImpl.compute_records_statistics(dataset.records)

    split_stats_dict: Dict[str, SplitStats] = {}
    splits_meta = dataset.metadata.get('splits', {})
    if splits_meta:
        split_stats_dict = compute_split_stats_from_dataset(dataset, splits_meta)
    
    return PropagatedStats(
        total_annotations=summary["total_annotations"],
        annotations_by_aspect=_with_default_aspects(summary["annotations_by_aspect"]),
        unique_terms_by_aspect=_with_default_aspects(summary["unique_terms_by_aspect"]),
        proteins_by_aspect=_with_default_aspects(summary["proteins_by_aspect"]),
        avg_annotations_per_protein=summary["avg_annotations_per_protein"],
        split_stats=split_stats_dict
    )


def compute_split_stats_from_dataset(dataset, splits_meta: Dict[str, set]) -> Dict[str, SplitStats]:
    """
    Compute statistics for each split from a dataset with splits metadata.
    
    Args:
        dataset: ProteinDataset with records
        splits_meta: Dictionary mapping split names to sets of protein IDs
        
    Returns:
        Dictionary mapping split names to SplitStats
    """
    return _split_stats_dict_from_manager(
        _ProteinDatasetManagerImpl.compute_split_statistics_from_metadata(dataset, splits_meta)
    )


def format_aspect_distribution(proteins_by_aspect: Dict[str, int], annotations_by_aspect: Dict[str, int], 
                                aspect_order: List[str] = None) -> str:
    """
    Format aspect distribution for display.
    
    Args:
        proteins_by_aspect: Dict mapping aspect names to protein counts
        annotations_by_aspect: Dict mapping aspect names to annotation counts
        aspect_order: Optional list specifying the order of aspects (default: ['MFO', 'BPO', 'CCO'])
        
    Returns:
        Formatted string like "MFO: 70,584 proteins/536,058 annots, BPO: 82,874 proteins/3,068,017 annots"
    """
    if aspect_order is None:
        aspect_order = ['MFO', 'BPO', 'CCO']
    
    aspects_output = []
    for aspect in aspect_order:
        prot_count = proteins_by_aspect.get(aspect, 0)
        ann_count = annotations_by_aspect.get(aspect, 0)
        if prot_count > 0 or ann_count > 0:
            aspects_output.append(f"{aspect}: {prot_count:,} proteins/{ann_count:,} annots")
    
    return ', '.join(aspects_output)


def _latex_escape(value: Any) -> str:
    """Escape common LaTeX special characters in generated table text."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    text = str(value)
    return "".join(replacements.get(char, char) for char in text)


def _latex_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def _latex_float(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return f"{0.0:.{digits}f}"


def _latex_label_fragment(value: str) -> str:
    fragment = "".join(
        char.lower() if char.isalnum() else "-"
        for char in str(value)
    ).strip("-")
    while "--" in fragment:
        fragment = fragment.replace("--", "-")
    return fragment or "benchmark"


def _latex_table(
    *,
    columns: Sequence[str],
    rows: Iterable[Sequence[Any]],
    caption: str,
    label: str,
    align: Optional[str] = None,
) -> str:
    rows = list(rows)
    if align is None:
        align = "l" + "r" * (len(columns) - 1)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{_latex_escape(label)}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(_latex_escape(column) for column in columns) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(str(cell) for cell in row) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


_BASE_SPLIT_NAMES = {
    "train": "Train",
    "val": "Validation",
    "test": "Test",
}


def _split_display_name(split_name: str) -> str:
    if split_name in _BASE_SPLIT_NAMES:
        return _BASE_SPLIT_NAMES[split_name]
    # subset names like "test_lt_40" → "Test (struct $<$ 0.40)"
    import re
    m = re.match(r"^(train|val|test)_lt_(\d+)$", split_name)
    if m:
        partition, threshold = m.group(1), int(m.group(2))
        return f"{_BASE_SPLIT_NAMES[partition]} (struct < 0.{threshold:02d})"
    return str(split_name).replace("_", " ").title()


def _ordered_split_names(splits: Dict[str, "SplitStats"]) -> List[str]:
    """Order: train, val, test, then test_lt_* sorted by threshold descending."""
    base_order = [s for s in ("train", "val", "test") if s in splits]
    extras = [s for s in splits.keys() if s not in _BASE_SPLIT_NAMES]

    import re
    def threshold_key(name: str):
        m = re.match(r"^(train|val|test)_lt_(\d+)$", name)
        if m:
            return (("train", "val", "test").index(m.group(1)), -int(m.group(2)))
        return (99, name)

    extras.sort(key=threshold_key)
    return base_order + extras


def _overview_rows(stats: BenchmarkStats) -> List[List[str]]:
    rows = [
        [
            "All",
            _latex_int(stats.total_proteins),
            _latex_int(stats.total_annotations),
            _latex_float(stats.avg_annotations_per_protein),
            _latex_int(stats.proteins_with_structures),
        ]
    ]
    for split_name in _ordered_split_names(stats.splits):
        split = stats.splits.get(split_name)
        if not split:
            continue
        rows.append(
            [
                _split_display_name(split_name),
                _latex_int(split.protein_count),
                _latex_int(split.annotation_count),
                _latex_float(split.avg_annotations_per_protein),
                _latex_int(split.proteins_with_structures),
            ]
        )
    return rows


def _aspect_rows(stats: BenchmarkStats, aspect_order: Sequence[str]) -> List[List[str]]:
    rows: List[List[str]] = []

    def append_scope_rows(
        scope: str,
        proteins_by_aspect: Dict[str, int],
        unique_terms_by_aspect: Dict[str, int],
        annotations_by_aspect: Dict[str, int],
    ) -> None:
        for aspect in aspect_order:
            proteins = proteins_by_aspect.get(aspect, 0)
            terms = unique_terms_by_aspect.get(aspect, 0)
            annotations = annotations_by_aspect.get(aspect, 0)
            if proteins or terms or annotations:
                rows.append(
                    [
                        _latex_escape(scope),
                        _latex_escape(aspect),
                        _latex_int(proteins),
                        _latex_int(terms),
                        _latex_int(annotations),
                    ]
                )

    append_scope_rows(
        "All",
        stats.proteins_by_aspect,
        stats.unique_terms_by_aspect,
        stats.annotations_by_aspect,
    )

    for split_name in _ordered_split_names(stats.splits):
        split = stats.splits.get(split_name)
        if not split:
            continue
        append_scope_rows(
            _split_display_name(split_name),
            split.proteins_by_aspect,
            split.unique_terms_by_aspect,
            split.annotations_by_aspect,
        )

    return rows


def _support_threshold_rows(
    stats: BenchmarkStats,
    aspect_order: Sequence[str],
) -> List[List[str]]:
    rows: List[List[str]] = []
    ordered_support = sorted(
        (stats.support_thresholds or {}).items(),
        key=lambda item: int(item[1].get("support_threshold", 0)),
    )
    for label, support_stats in ordered_support:
        threshold = support_stats.get("support_threshold", label.lstrip("s"))
        for aspect in aspect_order:
            proteins = support_stats.get("proteins_by_aspect", {}).get(aspect, 0)
            terms = support_stats.get("unique_terms_by_aspect", {}).get(aspect, 0)
            annotations = support_stats.get("annotations_by_aspect", {}).get(aspect, 0)
            if proteins or terms or annotations:
                rows.append(
                    [
                        _latex_escape(f"S{threshold}"),
                        _latex_escape(aspect),
                        _latex_int(proteins),
                        _latex_int(terms),
                        _latex_int(annotations),
                    ]
                )
    return rows


def format_benchmark_stats_latex(
    stats: BenchmarkStats,
    *,
    aspect_order: Optional[Sequence[str]] = None,
    caption_prefix: Optional[str] = None,
    label_prefix: Optional[str] = None,
    include_support_thresholds: bool = True,
) -> str:
    """Render benchmark statistics as copy-paste-ready LaTeX tables."""
    aspect_order = tuple(aspect_order or ("MFO", "BPO", "CCO"))
    caption_prefix = caption_prefix or f"{stats.name} benchmark"
    label_prefix = label_prefix or f"tab:{_latex_label_fragment(stats.name)}"

    tables = [
        "% Generated by ProFuSE. Requires only standard LaTeX tabular support.",
        _latex_table(
            columns=[
                "Split",
                "Proteins",
                "GO annotations",
                "Avg. annotations/protein",
                "Proteins with structures",
            ],
            rows=_overview_rows(stats),
            caption=f"{caption_prefix} dataset statistics.",
            label=f"{label_prefix}-overview",
            align="lrrrr",
        ),
    ]

    aspect_rows = _aspect_rows(stats, aspect_order)
    if aspect_rows:
        tables.append(
            _latex_table(
                columns=[
                    "Scope",
                    "Aspect",
                    "Proteins",
                    "GO terms",
                    "GO annotations",
                ],
                rows=aspect_rows,
                caption=f"{caption_prefix} Gene Ontology aspect statistics.",
                label=f"{label_prefix}-aspects",
                align="llrrr",
            )
        )

    if include_support_thresholds:
        support_rows = _support_threshold_rows(stats, aspect_order)
        if support_rows:
            tables.append(
                _latex_table(
                    columns=[
                        "Label space",
                        "Aspect",
                        "Proteins",
                        "GO terms",
                        "GO annotations",
                    ],
                    rows=support_rows,
                    caption=f"{caption_prefix} support-threshold label-space statistics.",
                    label=f"{label_prefix}-support",
                    align="llrrr",
                )
            )

    return "\n\n".join(tables).rstrip() + "\n"


def write_benchmark_stats_latex(stats: BenchmarkStats, output_path: Path, **kwargs: Any) -> Path:
    """Write benchmark statistics LaTeX tables and return the resolved path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(format_benchmark_stats_latex(stats, **kwargs), encoding="utf-8")
    return output_path
