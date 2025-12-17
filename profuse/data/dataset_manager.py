from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Callable, Union
import json
import torch
from torch.utils.data import Dataset, DataLoader

from profuse.data.dataset import ProteinDataset, ProteinRecord, OntologyAspect
from profuse.data.io import load_cafa5, load_cafa6, load_pdbch
from profuse.data.benchmarks.downloader import BenchmarkDownloader  
from profuse.data.io.loader_registry import get_loader
from profuse.data.benchmarks.registry import benchmark_registry, BenchmarkSpec
from profuse.data.goontology import GOOntology
# Optional format loaders (keep these imports if you want format-based loading too)
from profuse.data.io.cafa import load_cafa5, load_cafa6, load_cafa3
from profuse.data.io.pdbch import load_pdbch
from profuse.data.io.blastknn import load_blastknn



logger = logging.getLogger(__name__)

DatasetFormat = Literal[
    "cafa3",
    "cafa5",
    "cafa6",
    "pdbch",
    "blast_knn",
    "json",
    "parquet",
]

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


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
    format : {"cafa5","cafa6","pdbch","json","parquet"}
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
    ) -> None:
        self.root: Optional[Path] = Path(source) if source is not None else None
        self.format: Optional[DatasetFormat] = format
        self.aspect: Optional[OntologyAspect] = aspect
        self.dataset_name: Optional[str] = dataset_name
        self.download_if_missing = bool(download_if_missing)

        self.transform_labels = bool(transform_labels)
        self.num_classes = num_classes
        self.report_stats = bool(report_stats)

        self.support_threshold = support_threshold
        self.go_obo_path: Optional[Path] = Path(go_obo_path) if go_obo_path is not None else None

        self.dataset: ProteinDataset = ProteinDataset()
        self.go_terms_to_ids: Dict[str, int] = {}

        self._loaded_raw: bool = False
        self._prepared: bool = False


     # --------------------------
    # Public API
    # --------------------------

    def ensure_ready(self, *, prepared: bool = True) -> None:
        """
        Ensure dataset is loaded. If `prepared=True`, also runs the processing pipeline.
        """
        if not self._loaded_raw:
            self._ensure_source_exists_or_download()
            self.load_raw()
            self._loaded_raw = True

        if prepared and not self._prepared:
            self.prepare()
            self._prepared = True

    def load_raw(self) -> None:
        """
        Load dataset records only (no propagation/pruning/filtering/labels).
        """
        if self.root is None:
            raise ValueError("ProteinDatasetManager.root is None. Provide `source=` or set dataset_name + download.")

        loader, loader_root = self._resolve_loader()

        logger.info(
            "Loading raw dataset: dataset_name=%s format=%s root=%s (loader_root=%s, loader=%s)",
            self.dataset_name, self.format, self.root, loader_root, getattr(loader, "__name__", str(loader)),
        )

        ds = loader(loader_root)

        if not isinstance(ds, ProteinDataset):
            raise TypeError(f"Loader returned {type(ds)}; expected ProteinDataset")

        if not ds.records:
            raise RuntimeError(f"Loaded dataset is empty from {loader_root}")

        self.dataset = ds

        if self.report_stats:
            self.dataset._log_statistics()

    def prepare(self) -> None:
        """
        Post-processing pipeline (optional):
          - fix aspects + propagate if go_obo_path exists
          - prune terms by support_threshold
          - filter by aspect
          - build label mapping + transform labels
        """
        # 1) propagate / fix aspects
        if self.go_obo_path is not None and self.go_obo_path.exists():
            logger.info("GO OBO provided at %s → fixing aspects + propagating annotations", self.go_obo_path)
            go = GOOntology()
            go.load(obo_file=self.go_obo_path)

            self.dataset, stats = self.dataset.fix_go_aspects(go, inplace=True)
            logger.info("Aspect updates: %d", stats.get("aspect_updates", 0))

            self.dataset, stats_prop = self.dataset.propagate_go_annotations(go, inplace=True)
            logger.info("Propagation done (aspect_updates=%d)", stats_prop.get("aspect_updates", 0))
        else:
            if self.go_obo_path is not None:
                logger.warning("go_obo_path=%s does not exist; skipping propagation.", self.go_obo_path)

        # 2) prune
        if self.support_threshold is not None:
            logger.info("Pruning GO terms by protein-level support ≥ %d", self.support_threshold)
            self.dataset, stats_prune = self.dataset.prune_go_terms_by_support(
                min_support=self.support_threshold,
                inplace=True,
            )
            logger.info(
                "Pruning stats: removed_terms=%d kept_terms=%d",
                stats_prune.get("removed_terms", 0),
                stats_prune.get("kept_terms", 0),
            )

        # 3) aspect filter
        if self.aspect is not None:
            logger.info("Filtering dataset to aspect=%s", self.aspect)
            self.dataset.filter_by_aspect(self.aspect, inplace=True)

        # 4) labels (optional)
        self.go_terms_to_ids = {}
        if self.transform_labels:
            terms = sorted(self.dataset.get_go_terms(self.aspect))
            self.go_terms_to_ids = {t: i for i, t in enumerate(terms)}

            if self.num_classes is not None and self.num_classes != len(self.go_terms_to_ids):
                raise ValueError(
                    f"num_classes={self.num_classes} != discovered label space size {len(self.go_terms_to_ids)}"
                )
            self.num_classes = len(self.go_terms_to_ids)

            logger.info("Transforming labels to multi-hot (num_classes=%d)", self.num_classes)
            self.dataset.transform_labels(self.go_terms_to_ids, multi_hot=True)

        if self.report_stats:
            self.dataset._log_statistics()

    def get_split_records(self, split: Literal["train", "val", "test"], *, prepared: bool = True) -> List[ProteinRecord]:
        self.ensure_ready(prepared=prepared)
        return [r for r in self.dataset.records.values() if r.metadata.get("split") == split]

    def get_ids_and_labels(self, split: Literal["train", "val", "test"]) -> Tuple[List[str], torch.Tensor]:
        """
        Requires prepared=True because it needs record.labels.
        """
        self.ensure_ready(prepared=True)
        recs = self.get_split_records(split, prepared=True)
        ids = [r.uid for r in recs]
        labels = torch.tensor([r.labels for r in recs], dtype=torch.float32)
        return ids, labels

    def id_mapping(self) -> Dict[str, int]:
        """
        Requires prepared=True because mapping exists only after label space is built.
        """
        self.ensure_ready(prepared=True)
        if not self.transform_labels:
            raise RuntimeError("transform_labels=False, so no GO term → id mapping is available.")
        if not self.go_terms_to_ids:
            raise RuntimeError("Label mapping is empty; ensure prepare() ran.")
        return self.go_terms_to_ids

    def save_go_terms_to_ids(self, path: Union[str, Path]) -> None:
        self.ensure_ready(prepared=True)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.go_terms_to_ids, f, indent=2)

    # --------------------------
    # Internals: download + resolve loader
    # --------------------------

    def _exists_locally(self) -> bool:
        return self.root is not None and self.root.exists() and any(self.root.iterdir())

    def _ensure_source_exists_or_download(self) -> None:
        """
        If dataset is missing locally, optionally downloads it using BenchmarkDownloader
        and sets `self.root` to the benchmark root directory.
        """
        if self._exists_locally():
            return

        if not self.download_if_missing or not self.dataset_name:
            raise FileNotFoundError(
                f"Dataset not found at {self.root}. "
                f"Set download_if_missing=True and provide dataset_name to auto-fetch."
            )

        # Decide where to download
        from profuse.data.utils import get_data_root

        if self.root is None:
            benchmarks_dir = get_data_root() / "benchmarks" / self.dataset_name
        else:
            benchmarks_dir = self.root

        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        spec = benchmark_registry.get(self.dataset_name)
        logger.info("Dataset missing → downloading benchmark '%s' into %s", spec.name, benchmarks_dir)

        dl = BenchmarkDownloader(benchmarks_dir)
        dl.download(self.dataset_name)

        # IMPORTANT:
        # - BenchmarkDownloader typically extracts under `benchmarks_dir / spec.extracted_dir`.
        # - We keep `self.root = benchmarks_dir` as the "benchmark root",
        #   and `_resolve_loader()` will point loaders at the right extracted dir.
        self.root = benchmarks_dir

        # Default GO OBO (common for your releases)
        if self.go_obo_path is None:
            maybe_obo = benchmarks_dir / "go-basic.obo"
            if maybe_obo.exists():
                self.go_obo_path = maybe_obo

    def _resolve_loader(self) -> Tuple[Callable[[Path], ProteinDataset], Path]:
        """
        Returns (loader_fn, loader_root).

        Priority:
          1) dataset_name → benchmark_registry spec.loader_fn (if available)
             - loader_root = root / spec.extracted_dir if that exists else root
             - if spec.format exists and you didn't pass format, use it
          2) format-based loader (json/parquet/cafa/pdbch/blast_knn)
        """
        if self.root is None:
            raise ValueError("root/source is None")

        # 1) benchmark registry
        if self.dataset_name is not None:
            spec: BenchmarkSpec = benchmark_registry.get(self.dataset_name)

            # If user didn't pass `format`, adopt spec.format (nice DX)
            # if self.format is None and spec.format is not None:
            #     # type: ignore[assignment]
            #     self.format = spec.format  # keep as string-compatible with DatasetFormat union

            # Pick loader root:
            extracted = self.root / spec.extracted_dir if spec.extracted_dir else self.root
            loader_root = extracted if extracted.exists() else self.root

            if spec.loader_fn is not None:
                return spec.loader_fn, loader_root

            logger.warning(
                f"Benchmark '{spec.name}' has no loader_fn yet (format={spec.format}). "
                f"Implement a loader or set format=... and load locally."
            )

        # TODO: revise the fallback logic here
        # 2) format-based loader
        print(self.format)
        if self.format is None:
            logger.info("No custom loader_fn found; falling back to format-based loading for dataset '%s'", spec.name)
            # Default: load all splits and merge
            def _load_all_splits(root: Path) -> ProteinDataset:
                train_ds = ProteinDataset.load_proteins(self.root, "train")
                logger.info("Loaded %d training records", len(train_ds.records))
                val_ds = ProteinDataset.load_proteins(self.root, "val")
                test_ds = ProteinDataset.load_proteins(self.root, "test")
                return train_ds + val_ds + test_ds
            return _load_all_splits, self.root

        fmt = self.format

        if fmt == "json" or fmt == "parquet":
            def _load_flat(root: Path) -> ProteinDataset:
                ds = ProteinDataset()
                ds.load(str(root), format=fmt)  # ProteinDataset handles file/dir selection
                return ds
            return _load_flat, self.root
        

        if fmt == "cafa5":
            return load_cafa5, self.root
        if fmt == "cafa6":
            return load_cafa6, self.root
        if fmt == "cafa3":
            return load_cafa3, self.root
        if fmt == "pdbch":
            return load_pdbch, self.root
        if fmt == "blast_knn":
            return load_blastknn, self.root

        raise ValueError(f"Unsupported format: {fmt}")

if __name__ == "__main__":
    mgr = ProteinDatasetManager(
        dataset_name="cafa5",
        download_if_missing=True,
        aspect=None,              # don't filter yet if you're splitting first
        transform_labels=False,   # splitting doesn't need label-space
        report_stats=True,
    )

    mgr.ensure_ready(prepared=False)
    ds = mgr.dataset  # ProteinDataset loaded by load_cafa5(...)

    
    mgr = ProteinDatasetManager(
        dataset_name="cafa5",
        download_if_missing=True,
        aspect="MFO",
        go_obo_path=".../go-basic.obo",  # or let it auto-detect if present in benchmark root
        support_threshold=20,
        transform_labels=True,
    )

    mgr.ensure_ready(prepared=True)
    train_ids, train_y = mgr.get_ids_and_labels("train")
