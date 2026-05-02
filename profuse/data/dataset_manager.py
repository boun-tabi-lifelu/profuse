import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple
import json
import torch
from torch.utils.data import Dataset, DataLoader

from profuse.data.dataset import ProteinDataset, ProteinRecord, OntologyAspect
from profuse.data.io import load_cafa3, load_cafa5, load_cafa6, load_cafa_auto, load_pdbch
from profuse.data.io.loader_registry import get_loader
from profuse.data.benchmarks.registry import benchmark_registry
from profuse.data.goontology import GOOntology
from profuse.label_space import load_dataset_metadata

try:
    from profuse.data.benchmarks.downloader import BenchmarkDownloader
except ModuleNotFoundError:
    BenchmarkDownloader = None  # type: ignore[assignment]

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

DatasetFormat = Literal[
    "cafa",
    "cafa3",
    "cafa4",
    "cafa5",
    "cafa6",
    "cafa_auto",
    "pdbch",
    "blast_knn",
    "json",
    "parquet",
    "hdf5",
    "lmdb",
]
TestTargets = Literal["annotated", "superset"]

# =============================
# Manager: owns data lifecycle
# =============================
class ProteinDatasetManager:
    """Owns dataset lifecycle (download → load → filter → label mapping).

    Parameters
    ----------
    source : Path | str
        Either a local directory with the dataset, or a base directory where
        the dataset will be downloaded/extracted.
    format : {"cafa","cafa3","cafa4","cafa5","cafa6","pdbch","json","parquet","hdf5","lmdb",...}
        Dataset format loader to use.
    aspect : {"MFO","BPO","CCO"}
        GO aspect filter applied after loading.
    dataset_name : Optional[str]
        If provided and `source` is empty/missing, use `BenchmarkDownloader` to
        fetch this dataset name (e.g., "cafa5", "blast_knn"). The dataset will
        be extracted under `source` and then loaded.
    download_if_missing : bool
        If True and dataset is missing locally, triggers download automatically
        using `BenchmarkDownloader`.
    transform_labels : bool
        Transform labels to vectors in aspect label space.
    num_classes : Optional[int]
        If provided, validates the discovered label space size.
    report_stats : bool
        If True, reports dataset statistics after loading and processing.
    support_threshold : Optional[int]
        If provided, prunes GO terms with protein-level support below this threshold.
    go_obo_path : Optional[Path]
        Path to GO OBO file for annotation propagation.
    filter_terms_to_ontology : bool
        If True, removes GO annotations absent from the loaded OBO before
        building the label map. This keeps labels compatible with OBO-derived
        GO embedding archives.
    """

    def __init__(
        self,
        source: Optional[Path | str] = None,
        format: Optional[DatasetFormat] = None,
        aspect: Optional[OntologyAspect] = None,
        dataset_name: Optional[str] = None, 
        download_if_missing: bool = True,
        transform_labels: bool = True,
        num_classes: Optional[int] = None,
        report_stats: bool = False,
        support_threshold: Optional[int] = None,
        go_obo_path: Optional[Path] = None,
        exclude_terms: Optional[List[str]] = None,
        exclude_generic: bool = True,
        filter_terms_to_ontology: bool = True,
        test_targets: TestTargets = "annotated",
    ) -> None:
        self.root = Path(source) if source else None
        self.format = format
        self.aspect = aspect
        self.dataset_name = dataset_name
        self.download_if_missing = download_if_missing
        self.transform_labels = transform_labels
        self.num_classes = num_classes
        self.report_stats = report_stats
        self.go_obo_path = Path(go_obo_path) if go_obo_path else None
        self.exclude_terms: List[str] = exclude_terms if exclude_terms is not None else []
        self.exclude_generic: bool = exclude_generic
        self.filter_terms_to_ontology = filter_terms_to_ontology
        self.support_threshold = support_threshold  
        self.test_targets: TestTargets = test_targets

        self.dataset: ProteinDataset = ProteinDataset()
        self.go_terms_to_ids: Dict[str, int] = {}
        self._loaded = False


    def ensure_ready(self) -> None:
        if self._loaded:
            return

        if not self._exists_locally():
            if not self.download_if_missing or not self.dataset_name:
                raise FileNotFoundError(
                    f"Dataset not found at {self.root}. "
                    f"Set download_if_missing=True and provide dataset_name to auto-fetch."
                )
            # Get benchmarks directory from data utils if root is None
            from profuse.data.utils import get_data_root
            if self.root is None:
                benchmarks_dir = get_data_root() / "benchmarks" / self.dataset_name
            else:
                benchmarks_dir = self.root
            downloader_cls = BenchmarkDownloader
            if downloader_cls is None:
                from profuse.data.benchmarks.downloader import BenchmarkDownloader as downloader_cls
            logger.info("Dataset not found at %s — invoking BenchmarkDownloader('%s')", self.root, self.dataset_name)
            dl = downloader_cls(benchmarks_dir)
            extracted = dl.download(self.dataset_name)
            # For benchmarks, use the benchmark root directory (where files are actually located after flattening)
            # not the extracted subdirectory path
            self.root = benchmarks_dir

        self._load()
        self._loaded = True

    @staticmethod
    def _base_uid(uid: str) -> str:
        """Normalize repeated IDs like `P12345_1` back to their source protein ID."""
        if "_" in uid:
            stem, suffix = uid.rsplit("_", 1)
            if suffix.isdigit():
                return stem
        return uid

    def _records_from_split_ids(
        self,
        split: Literal["train", "val", "test"],
        split_ids: List[str],
        source_name: str,
    ) -> List[ProteinRecord]:
        """Match split IDs against record IDs, tolerating duplicated UID suffixes."""
        wanted = {str(uid) for uid in split_ids}
        records: List[ProteinRecord] = []
        for uid, record in self.dataset.records.items():
            base_uid = self._base_uid(uid)
            if uid in wanted or base_uid in wanted:
                record.metadata.setdefault("split", split)
                records.append(record)

        if records:
            logger.info(
                "Recovered split '%s' from %s: %d records",
                split,
                source_name,
                len(records),
            )
        return records

    def _split_ids_from_dataset_metadata(
        self,
        split: Literal["train", "val", "test"],
    ) -> List[str]:
        """Return split IDs from dataset-level metadata when available."""
        splits_meta = self.dataset.metadata.get("splits", {}) or {}
        raw = splits_meta.get(split)
        if raw is None:
            return []
        if isinstance(raw, dict):
            if "uids" in raw and isinstance(raw["uids"], (list, tuple, set)):
                return [str(uid) for uid in raw["uids"]]
            return [str(uid) for uid, include in raw.items() if include]
        if isinstance(raw, (list, tuple, set)):
            return [str(uid) for uid in raw]
        return []

    def _split_ids_from_file(
        self,
        split: Literal["train", "val", "test"],
    ) -> List[str]:
        """Read split IDs from `<split>.txt` when present beside the dataset."""
        if self.root is None:
            return []

        split_file = (self.root if self.root.is_dir() else self.root.parent) / f"{split}.txt"
        if not split_file.exists():
            return []

        split_ids: List[str] = []
        try:
            with split_file.open("r", encoding="utf-8") as f:
                first_line = f.readline().strip()
                f.seek(0)

                if "," in first_line and first_line.lower().startswith("uid"):
                    reader = csv.DictReader(f)
                    for row in reader:
                        uid = row.get("uid")
                        if uid:
                            split_ids.append(uid)
                else:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            split_ids.append(line)
        except Exception as exc:
            logger.warning("Could not parse split file %s: %s", split_file, exc)
            return []

        return split_ids

    def get_split_records(self, split: Literal["train", "val", "test"]) -> List[ProteinRecord]:
        self.ensure_ready()

        direct = [r for r in self.dataset.records.values() if r.metadata.get("split") == split]
        if direct:
            return direct

        from_metadata = self._split_ids_from_dataset_metadata(split)
        if from_metadata:
            recovered = self._records_from_split_ids(split, from_metadata, "dataset metadata")
            if recovered:
                return recovered

        from_file = self._split_ids_from_file(split)
        if from_file:
            recovered = self._records_from_split_ids(split, from_file, f"{split}.txt")
            if recovered:
                return recovered

        logger.warning(
            "No records found for split '%s' via record metadata, dataset metadata, or split files",
            split,
        )
        return []

    # TODO: check if this is needed
    def get_ids_and_labels(self, split: Literal["train","val","test"]) -> Tuple[List[str], torch.Tensor]:
        self.ensure_ready()
        recs = self.get_split_records(split)
        ids = [r.uid for r in recs]
        labels = torch.tensor([r.labels for r in recs], dtype=torch.float32)
        return ids, labels

    def id_mapping(self) -> Dict[str, int]:
        """Return GO term → numeric id mapping after labels are transformed."""
        if not self.transform_labels:
            raise RuntimeError(
                "transform_labels=False, so no GO term → id mapping is available."
            )
        if not self.go_terms_to_ids:
            raise RuntimeError(
                "Label mapping is empty. Make sure you have called `.load()` / "
                "the method that builds labels before accessing id_mapping()."
            )
        return self.go_terms_to_ids


    def _exists_locally(self) -> bool:
        if self.root is None or not self.root.exists():
            return False
        if self.root.is_file():
            return True
        if self.root.is_dir():
            return any(self.root.iterdir())
        return False

    def _infer_local_format(self) -> Optional[str]:
        """
        Infer dataset format from the local source path.
        """
        if self.root is None:
            return None

        path = self.root
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".json":
                return "json"
            if suffix == ".parquet":
                return "parquet"
            if suffix in {".h5", ".hdf5"}:
                return "hdf5"
            if suffix == ".lmdb":
                return "lmdb"
            if suffix in {".fasta", ".fa", ".fas"}:
                return "cafa_auto"
            return None

        if path.is_dir():
            if (path / "data.mdb").exists():
                return "lmdb"
            if (path / "dataset.lmdb").exists():
                return "lmdb"
            if (path / "dataset.h5").exists() or (path / "dataset.hdf5").exists():
                return "hdf5"
            if (path / "dataset.parquet").exists():
                return "parquet"
            if (path / "dataset.json").exists():
                return "json"
            if self._has_split_style_files(path):
                return "split_proteins"
            if (path / "nrPDB-GO_annot.tsv").exists():
                return "pdbch"
            if (path / "Train" / "train_sequences.fasta").exists() and (path / "Train" / "train_terms.tsv").exists():
                return "cafa_auto"
        return None

    @staticmethod
    def _has_split_style_files(root: Path) -> bool:
        """
        Return True if any train/val/test pair of sequence+annotation files exists.
        """
        for split in ("train", "val", "test"):
            seq_file = root / f"{split}_sequences.fasta"
            ann_file = root / f"{split}_annotations.tsv"
            if seq_file.exists() and ann_file.exists():
                return True
        return False

    def _load_split_style_dataset(self, root: Path) -> ProteinDataset:
        """
        Load split-wise files:
            <split>_sequences.fasta, <split>_annotations.tsv, and optional <split>.txt
        using ProteinDataset.load_proteins.
        """
        split_datasets: Dict[str, ProteinDataset] = {}
        for split in ("train", "val", "test"):
            seq_file = root / f"{split}_sequences.fasta"
            ann_file = root / f"{split}_annotations.tsv"
            if not (seq_file.exists() and ann_file.exists()):
                continue
            split_datasets[split] = ProteinDataset.load_proteins(
                root=root,
                split=split,
                split_type=None,
                log_stats=False,
            )

        if not split_datasets:
            raise FileNotFoundError(
                f"No split files found in {root}. "
                f"Expected at least one pair of <split>_sequences.fasta and <split>_annotations.tsv."
            )

        merged = ProteinDataset()
        for split in ("train", "val", "test"):
            if split in split_datasets:
                merged = merged + split_datasets[split]

        merged.metadata["splits"] = {
            split: set(ds.records.keys()) for split, ds in split_datasets.items()
        }
        merged.metadata["source_format"] = "split_proteins"
        return merged

    def _load_by_format(self, format_name: str) -> ProteinDataset:
        """
        Load dataset for a specific format.
        """
        if self.root is None:
            raise FileNotFoundError("Dataset source path is not set.")

        fmt = format_name.lower()
        source = self.root

        if fmt in {"json", "parquet", "hdf5", "lmdb"}:
            ds = ProteinDataset()
            ds.load(source, format=fmt)  # type: ignore[arg-type]
            return ds

        if fmt == "split_proteins":
            split_root = source if source.is_dir() else source.parent
            return self._load_split_style_dataset(split_root)

        specific_loaders: Dict[str, Callable[[str], ProteinDataset]] = {
            "cafa": lambda p: load_cafa_auto(p, test_targets=self.test_targets),
            "cafa_auto": lambda p: load_cafa_auto(p, test_targets=self.test_targets),
            "cafa3": lambda p: load_cafa3(p, test_targets=self.test_targets),
            "cafa4": lambda p: load_cafa_auto(p, test_targets=self.test_targets),  # best-effort fallback
            "cafa5": lambda p: load_cafa5(p, test_targets=self.test_targets),
            "cafa6": lambda p: load_cafa6(p, test_targets=self.test_targets),
            "pdbch": lambda p: load_pdbch(p),
        }
        if fmt in specific_loaders:
            return specific_loaders[fmt](str(source))

        try:
            loader = get_loader(fmt)
        except Exception as exc:
            raise ValueError(f"Unsupported format: {format_name}") from exc
        return loader(str(source))

    def _load(self) -> None:
        logger.info("Loading dataset %s with %s format from %s", self.dataset_name, self.format, self.root)
        if self.root is None:
            raise FileNotFoundError("Dataset source is not set.")

        dataset_metadata = load_dataset_metadata(self.root)
        if dataset_metadata is not None and "support_threshold" in dataset_metadata:
            metadata_support_threshold = dataset_metadata.get("support_threshold")
            if metadata_support_threshold is not None:
                metadata_support_threshold = int(metadata_support_threshold)
                if self.support_threshold is None:
                    self.support_threshold = metadata_support_threshold
                    logger.info(
                        "Inferred support_threshold=%d from dataset metadata at %s",
                        metadata_support_threshold,
                        Path(self.root).resolve(),
                    )
                elif int(self.support_threshold) != metadata_support_threshold:
                    raise ValueError(
                        "Configured support_threshold does not match local dataset metadata: "
                        f"{self.support_threshold} != {metadata_support_threshold} for {self.root}"
                    )

        dataset: Optional[ProteinDataset] = None

        # 1) If a known benchmark name is provided, prefer benchmark spec loading.
        if self.dataset_name:
            try:
                spec = benchmark_registry.get(self.dataset_name)
            except Exception:
                spec = None

            if spec is not None:
                resolved_format = (self.format or spec.format)

                if spec.loader_fn is not None:
                    logger.info("Using benchmark loader_fn for dataset '%s'", spec.name)
                    if spec.name in {"cafa3", "cafa5", "cafa6"}:
                        if spec.name == "cafa3":
                            dataset = load_cafa3(self.root, test_targets=self.test_targets)
                        elif spec.name == "cafa5":
                            dataset = load_cafa5(self.root, test_targets=self.test_targets)
                        else:
                            dataset = load_cafa6(self.root, test_targets=self.test_targets)
                    else:
                        try:
                            dataset = spec.loader_fn(self.root)
                        except TypeError:
                            dataset = spec.loader_fn(str(self.root))
                else:
                    if resolved_format is None:
                        resolved_format = self._infer_local_format()
                    if resolved_format is None:
                        raise ValueError(
                            f"Cannot determine format for benchmark '{spec.name}' at {self.root}."
                        )
                    logger.info(
                        "Benchmark '%s' has no loader_fn; loading with format '%s'",
                        spec.name,
                        resolved_format,
                    )
                    dataset = self._load_by_format(resolved_format)
            else:
                logger.info(
                    "Benchmark '%s' is not registered; falling back to local source loading.",
                    self.dataset_name,
                )

        # 2) Local loading path (or fallback when benchmark is unregistered).
        if dataset is None:
            resolved_format = self.format or self._infer_local_format()
            if resolved_format is None:
                raise ValueError(
                    f"Could not infer dataset format from source {self.root}. "
                    f"Set 'format' explicitly."
                )
            logger.info("Loading local dataset with format '%s'", resolved_format)
            dataset = self._load_by_format(resolved_format)

        self.dataset = dataset
        logger.info("Dataset loaded with %d records", len(self.dataset.records))
         
        logger.info("go_obo_path from spec: %s", self.go_obo_path)
        go_base = self.root if self.root.is_dir() else self.root.parent
        if self.go_obo_path is None:
            self.go_obo_path = go_base / "go-basic.obo"
        elif not self.go_obo_path.is_absolute():
            self.go_obo_path = go_base / self.go_obo_path

        logger.info("go_obo_path: %s", self.go_obo_path)
        logger.info("go_obo_path exists: %s", self.go_obo_path is not None and self.go_obo_path.exists())
        if self.go_obo_path is not None and self.go_obo_path.exists():
            logger.info(f"GO OBO file provided at {self.go_obo_path}, performing annotation aspect fixing and propagation.")
            # Load GO ontology for propagation
            logger.info("Loading GO ontology for annotation propagation...")
   
            go_ontology = GOOntology().load(obo_file=self.go_obo_path)
            self.dataset, stats = self.dataset.align_go_aspects(go_ontology)
            logger.info(f"Fixed {stats['aspect_updates']} annotation aspects")
            # Propagate (in place)
            self.dataset, stats_prop = self.dataset.propagate_go_annotations(go_ontology, inplace=True)
            logger.info(f"Updated {stats_prop['aspect_updates']} annotations with corrected aspects")
            logger.info(f"Excluding specified GO terms from dataset...")
            self.dataset.filter_go_terms(self.exclude_terms, exclude_generic=self.exclude_generic, inplace=True)
            logger.info(f"Excluded {len(self.exclude_terms)} GO terms from dataset.")

            if self.filter_terms_to_ontology:
                allowed_terms = go_ontology.terms()
                self.dataset, ontology_stats = self.dataset.filter_go_terms_to_allowed(
                    allowed_terms,
                    inplace=True,
                )
                logger.info(
                    "Filtered labels to OBO terms: removed %d annotations across %d terms; "
                    "dropped %d proteins without remaining labels",
                    ontology_stats["removed_annotations"],
                    ontology_stats["removed_terms"],
                    ontology_stats["dropped_records"],
                )
     
        if self.support_threshold is not None:
            logger.info(f"Pruning low-support GO terms (protein-level support ≥ {self.support_threshold})...")
            self.dataset, stats_prune = self.dataset.prune_go_terms_by_support(min_support=self.support_threshold, inplace=True)
            logger.info(f"Removed {stats_prune['removed_terms']} terms; kept {stats_prune['kept_terms']} terms")
                            
 

        # Filter by aspect and build label space mapping
        logger.info(f"Filtering dataset by aspect: {self.aspect}")
        if self.aspect is not None:
            self.dataset.filter_by_aspect(self.aspect, inplace=True)
       
        self.dataset._log_statistics()
        logger.info(f"Transforming labels")
        self.go_terms_to_ids = {t: i for i, t in enumerate(self.dataset.get_go_terms(self.aspect))}
        if self.num_classes is not None and self.num_classes != len(self.go_terms_to_ids):
            raise ValueError(
                f"num_classes={self.num_classes} != aspect label space size {len(self.go_terms_to_ids)}"
            )
        else:
            self.num_classes = len(self.go_terms_to_ids)
            logger.info(f"Number of classes, setting to: {self.num_classes}")

        if self.transform_labels:
            self.dataset.transform_labels(self.go_terms_to_ids, multi_hot=True)
        
        if self.report_stats:
            self.dataset._log_statistics()

    def save_go_terms_to_ids(self, path: str):
        """
        Save the GO terms to IDs mapping to a file.
        """
        with open(path, "w") as f:
            json.dump(self.go_terms_to_ids, f)



if __name__ == "__main__":

    mgr = ProteinDatasetManager(
        format="cafa5",
        aspect="MFO",
        dataset_name="profuse-cafa5",
        download_if_missing=True,
    )
    mgr.ensure_ready()
    logger.info("Dataset loaded and ready.")
