import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
import json
import torch
from torch.utils.data import Dataset, DataLoader

from profuse.data.dataset import ProteinDataset, ProteinRecord, OntologyAspect
from profuse.data.io import load_cafa5, load_cafa6, load_pdbch
from profuse.data.benchmarks.downloader import BenchmarkDownloader  
from profuse.data.io.loader_registry import get_loader
from profuse.data.benchmarks.registry import benchmark_registry
from profuse.data.goontology import GOOntology

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

DatasetFormat = Literal["cafa3", "cafa5", "cafa6", "pdbch", "json", "parquet", "hdf5", "lmdb"]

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
    format : {"cafa5","cafa6","pdbch","json","parquet","hdf5","lmdb"}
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
        exclude_terms: Optional[List[str]] = None,
        exclude_generic: bool = True,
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
        self.support_threshold = support_threshold  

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
            logger.info("Dataset not found at %s — invoking BenchmarkDownloader('%s')", self.root, self.dataset_name)
            dl = BenchmarkDownloader(benchmarks_dir)
            extracted = dl.download(self.dataset_name)
            # For benchmarks, use the benchmark root directory (where files are actually located after flattening)
            # not the extracted subdirectory path
            self.root = benchmarks_dir

        self._load()
        self._loaded = True

    def get_split_records(self, split: Literal["train", "val", "test"]) -> List[ProteinRecord]:
        self.ensure_ready()
        return [r for r in self.dataset.records.values() if r.metadata.get("split") == split]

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
        return self.root is not None and self.root.exists() and any(self.root.iterdir())

    def _load(self) -> None:
        logger.info("Loading dataset %s with %s format from %s", self.dataset_name, self.format, self.root)
        # TODO: decide on when to use benchmark loader and when to use local loader
        if self.dataset_name:
            try:
                spec = benchmark_registry.get(self.dataset_name)
            except Exception as e:
                logger.error("Error occurred while fetching benchmark spec: %s", e)
                spec = None
            if spec is None:
                loader = get_loader(self.format)
                logger.info("No benchmark spec found for dataset '%s'; using format-based loader '%s'", self.dataset_name, self.format)
                self.dataset = loader(self.root)
            # Priority order: custom loader_fn > registry format loader > fallback by format string
            if spec.loader_fn is not None:
                logger.info("Using custom loader_fn for dataset '%s'", spec.name)
                loader = spec.loader_fn
                self.dataset = loader(self.root)
            else: 
                # TODO: handle format-based loading in registry?
                logger.info("No custom loader_fn found; falling back to format-based loading for dataset '%s'", spec.name)
                train_ds = ProteinDataset.load_proteins(self.root, "train")
                logger.info("Loaded %d training records", len(train_ds.records))
                val_ds = ProteinDataset.load_proteins(self.root, "val")
                test_ds = ProteinDataset.load_proteins(self.root, "test")
                self.dataset = train_ds + val_ds + test_ds
                
                # Set up splits metadata for the merged dataset
                self.dataset.metadata["splits"] = {
                    "train": set(train_ds.records.keys()),
                    "val": set(val_ds.records.keys()),
                    "test": set(test_ds.records.keys())
                }
            # TODO: consider repurposing loader registry, with formats rather than dataset names
            # else:
         
        logger.info("go_obo_path from spec: %s", self.go_obo_path)
        if self.go_obo_path is None:
            self.go_obo_path = self.root / "go-basic.obo"
        else:
            self.go_obo_path = self.root / Path(self.go_obo_path)

        if not self.dataset.records:
            if self.format == 'parquet':
                logger.info("Loading dataset from Parquet format")
                self.dataset = ProteinDataset(); self.dataset.load(str(self.root), format="parquet")
            elif self.format == "hdf5":
                logger.info("Loading dataset from HDF5 format")
                self.dataset = ProteinDataset(); self.dataset.load(str(self.root), format="hdf5")
            elif self.format == "lmdb":
                logger.info("Loading dataset from LMDB format")
                self.dataset = ProteinDataset(); self.dataset.load(str(self.root), format="lmdb")
            elif self.format == "json":
                logger.info("Loading dataset from JSON format")
                self.dataset = ProteinDataset(); self.dataset.load(str(self.root), format="json")
            elif self.format == "cafa5":
                logger.info("Loading dataset from CAFA5 format")
                self.dataset = load_cafa5(self.root)
            elif self.format == "cafa6":
                logger.info("Loading dataset from CAFA6 format") 
                self.dataset = load_cafa6(self.root)
            elif self.format == "pdbch":
                logger.info("Loading dataset from PDBCH format")
                self.dataset = load_pdbch(self.root)
            else:
                raise ValueError(f"Unsupported format: {self.format}")
            logger.info("Dataset loaded with %d records", len(self.dataset.records))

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
