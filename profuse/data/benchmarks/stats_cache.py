"""
Benchmark statistics computation and caching system.

This module provides functionality to compute comprehensive statistics for benchmark datasets
and cache them for efficient retrieval.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, List, Any
from pathlib import Path
from datetime import datetime
import json
import logging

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


def compute_benchmark_stats(
    benchmark_name: str,
    dataset_dir: Path,
    dataset_format: str,
    loader_fn: Optional[callable] = None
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
    from profuse.data.dataset import ProteinDataset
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
                    'go-basic.obo', 'IA.txt', 'metadata.json']
    stats.key_files = []
    for pattern in key_patterns:
        matches = list(dataset_dir.rglob(pattern))
        if matches:
            stats.key_files.extend([str(m.relative_to(dataset_dir)) for m in matches])
    
    # Try to load dataset and compute statistics
    try:
        # Use ProteinDatasetManager to load the dataset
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
            # Overall statistics
            stats.total_proteins = len(dataset.records)
            
            # Count annotations and structures
            total_annotations = 0
            annotations_by_aspect = {}
            unique_terms_by_aspect = {}
            proteins_with_structures = 0
            
            for record in dataset.records.values():
                # Count annotations
                total_annotations += len(record.go_annotations)
                
                # Count by aspect
                for ann in record.go_annotations:
                    aspect = ann.aspect
                    if aspect:
                        annotations_by_aspect[aspect] = annotations_by_aspect.get(aspect, 0) + 1
                        if aspect not in unique_terms_by_aspect:
                            unique_terms_by_aspect[aspect] = set()
                        unique_terms_by_aspect[aspect].add(ann.term_id)
                
                # Count structures
                if record.structures:
                    proteins_with_structures += 1
            
            stats.total_annotations = total_annotations
            stats.annotations_by_aspect = annotations_by_aspect
            stats.unique_terms_by_aspect = {k: len(v) for k, v in unique_terms_by_aspect.items()}
            stats.proteins_with_structures = proteins_with_structures
            stats.proteins_sequence_only = stats.total_proteins - proteins_with_structures
            stats.structure_percentage = (proteins_with_structures / stats.total_proteins * 100) if stats.total_proteins > 0 else 0.0
            stats.avg_annotations_per_protein = total_annotations / stats.total_proteins if stats.total_proteins > 0 else 0.0
            
            # Compute split statistics
            split_names = ['train', 'test', 'val']
            for split_name in split_names:
                split_records = {}
                
                # Check if records have split metadata
                for uid, record in dataset.records.items():
                    metadata = getattr(record, 'metadata', {}) or {}
                    splits_meta = metadata.get('splits', {}) or {}
                    
                    # Check if this record belongs to the split
                    if splits_meta.get(split_name) or splits_meta.get('split') == split_name:
                        split_records[uid] = record
                
                if split_records:
                    split_stats = _compute_split_stats(split_name, split_records)
                    stats.splits[split_name] = split_stats
            
            # If no split metadata found, check for split files
            if not stats.splits:
                stats.splits = _compute_split_stats_from_files(dataset_dir, dataset)
        
    except Exception as e:
        logger.warning(f"Could not load dataset for statistics computation: {e}")
        logger.warning("File system statistics computed, but dataset statistics unavailable")
    
    return stats


def _compute_split_stats(split_name: str, records: Dict) -> SplitStats:
    """Compute statistics for a single split."""
    total_annotations = 0
    annotations_by_aspect = {}
    unique_terms_by_aspect = {}
    proteins_by_aspect = {}  # Track unique proteins per aspect
    proteins_with_structures = 0
    
    for record in records.values():
        # Count annotations
        total_annotations += len(record.go_annotations)
        
        # Count by aspect
        for ann in record.go_annotations:
            aspect = ann.aspect
            if aspect:
                annotations_by_aspect[aspect] = annotations_by_aspect.get(aspect, 0) + 1
                if aspect not in unique_terms_by_aspect:
                    unique_terms_by_aspect[aspect] = set()
                unique_terms_by_aspect[aspect].add(ann.term_id)
                
                # Track unique proteins per aspect
                if aspect not in proteins_by_aspect:
                    proteins_by_aspect[aspect] = set()
                proteins_by_aspect[aspect].add(record.uid)
        
        # Count structures
        if record.structures:
            proteins_with_structures += 1
    
    protein_count = len(records)
    return SplitStats(
        name=split_name,
        protein_count=protein_count,
        annotation_count=total_annotations,
        annotations_by_aspect=annotations_by_aspect,
        unique_terms_by_aspect={k: len(v) for k, v in unique_terms_by_aspect.items()},
        proteins_by_aspect={k: len(v) for k, v in proteins_by_aspect.items()},
        proteins_with_structures=proteins_with_structures,
        avg_annotations_per_protein=total_annotations / protein_count if protein_count > 0 else 0.0
    )


def _compute_split_stats_from_files(dataset_dir: Path, dataset) -> Dict[str, SplitStats]:
    """Compute split statistics from train.txt, test.txt, val.txt files."""
    import csv
    splits = {}
    
    split_files = {
        'train': 'train.txt',
        'test': 'test.txt',
        'val': 'val.txt'
    }
    
    for split_name, filename in split_files.items():
        split_file = dataset_dir / filename
        if split_file.exists():
            try:
                protein_ids = set()
                with open(split_file, 'r') as f:
                    # Try to detect if it's CSV format
                    first_line = f.readline().strip()
                    f.seek(0)
                    
                    if ',' in first_line and first_line.lower().startswith('uid'):
                        # CSV format with header
                        reader = csv.DictReader(f)
                        for row in reader:
                            if 'uid' in row:
                                protein_ids.add(row['uid'])
                    else:
                        # Plain text format (one ID per line)
                        for line in f:
                            line = line.strip()
                            if line and not line.startswith('#'):
                                protein_ids.add(line)
                
                # Filter records by split - handle both original and renamed IDs
                split_records = {}
                for uid, rec in dataset.records.items():
                    # Check if uid matches directly or is a renamed version (uid_1, uid_2, etc.)
                    base_uid = uid.rsplit('_', 1)[0] if '_' in uid and uid.rsplit('_', 1)[1].isdigit() else uid
                    if uid in protein_ids or base_uid in protein_ids:
                        split_records[uid] = rec
                
                if split_records:
                    splits[split_name] = _compute_split_stats(split_name, split_records)
                    logger.info(f"Computed split stats for {split_name}: {len(split_records)} proteins")
                else:
                    logger.warning(f"No matching proteins found for split {split_name} (split file has {len(protein_ids)} IDs)")
            except Exception as e:
                logger.warning(f"Error reading split file {split_file}: {e}")
    
    return splits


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
    total_annotations = sum(len(r.go_annotations) for r in dataset.records.values())
    annotations_by_aspect = {'MFO': 0, 'BPO': 0, 'CCO': 0}
    unique_terms_by_aspect = {'MFO': set(), 'BPO': set(), 'CCO': set()}
    proteins_by_aspect = {'MFO': set(), 'BPO': set(), 'CCO': set()}
    
    for record in dataset.records.values():
        for ann in record.go_annotations:
            aspect = ann.aspect
            if aspect in annotations_by_aspect:
                annotations_by_aspect[aspect] += 1
                unique_terms_by_aspect[aspect].add(ann.term_id)
                proteins_by_aspect[aspect].add(record.uid)
    
    total_proteins = len(dataset.records)
    avg_annotations_per_protein = total_annotations / total_proteins if total_proteins > 0 else 0.0
    
    # Compute split stats if metadata available
    split_stats_dict = {}
    splits_meta = dataset.metadata.get('splits', {})
    if splits_meta:
        split_stats_dict = compute_split_stats_from_dataset(dataset, splits_meta)
    
    return PropagatedStats(
        total_annotations=total_annotations,
        annotations_by_aspect=annotations_by_aspect,
        unique_terms_by_aspect={k: len(v) for k, v in unique_terms_by_aspect.items()},
        proteins_by_aspect={k: len(v) for k, v in proteins_by_aspect.items()},
        avg_annotations_per_protein=avg_annotations_per_protein,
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
    split_stats_dict = {}
    
    for split_name in ['train', 'val', 'test']:
        if split_name in splits_meta:
            split_protein_ids = splits_meta[split_name]
            
            # Calculate aspect-specific stats for this split
            aspect_stats = {
                'MFO': {'proteins': set(), 'annotations': 0},
                'BPO': {'proteins': set(), 'annotations': 0},
                'CCO': {'proteins': set(), 'annotations': 0}
            }
            unique_terms_by_aspect = {'MFO': set(), 'BPO': set(), 'CCO': set()}
            total_split_annotations = 0
            proteins_with_structures = 0
            
            for uid in split_protein_ids:
                if uid in dataset.records:
                    record = dataset.records[uid]
                    
                    # Count structures
                    if record.structures:
                        proteins_with_structures += 1
                    
                    for ann in record.go_annotations:
                        aspect = ann.aspect
                        if aspect in aspect_stats:
                            aspect_stats[aspect]['annotations'] += 1
                            aspect_stats[aspect]['proteins'].add(uid)
                            unique_terms_by_aspect[aspect].add(ann.term_id)
                            total_split_annotations += 1
            
            protein_count = len(split_protein_ids)
            split_stats_dict[split_name] = SplitStats(
                name=split_name,
                protein_count=protein_count,
                annotation_count=total_split_annotations,
                annotations_by_aspect={k: v['annotations'] for k, v in aspect_stats.items()},
                unique_terms_by_aspect={k: len(v) for k, v in unique_terms_by_aspect.items()},
                proteins_by_aspect={k: len(v['proteins']) for k, v in aspect_stats.items()},
                proteins_with_structures=proteins_with_structures,
                avg_annotations_per_protein=total_split_annotations / protein_count if protein_count > 0 else 0.0
            )
    
    return split_stats_dict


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
