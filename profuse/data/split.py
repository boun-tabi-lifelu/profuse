import logging
from pathlib import Path
import pandas as pd
from typing import Optional, ClassVar
from enum import Enum
from abc import ABC, abstractmethod
from typing import List, Literal, Dict, Set, Tuple, Any
from collections import defaultdict
from sklearn.model_selection import train_test_split
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.io.cafa import load_cafa, write_cafa5
from profuse.data.io.pdbch import write_pdbch
from profuse.data.sequence_utils import cdhit_wrapper, filter_by_similarity
import copy

logger = logging.getLogger(__name__)

class SplitType(Enum):
    """
    Split types for the dataset.
    """
    RANDOM = "random"
    TEMPORAL = "temporal"
    SPECIES = "species"
    SEQUENCE_SIMILARITY = "sequence_similarity"
    STRUCTURAL_SIMILARITY = "structural_similarity"


class BaseSplit(ABC):
    """
    Base class for all splits.
    Attributes:
        split_type: The type of split to perform.
        dataset_path: The path to the dataset to split.
        output_path: The path to save the split.
        test_ratio: The ratio of the dataset to allocate to the test set.
        val_ratio: The ratio of the dataset to allocate to the validation set.
        seed: The seed to use for the random split.
    """
    def __init__(self, split_type: SplitType, dataset_path: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):

        self.split_type = split_type
        self.dataset_path = Path(dataset_path)
        self.output_path = Path(output_path) if output_path else self.dataset_path.parent / f"{split_type.value}_split"
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.test_ratio = test_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.dataset = ProteinDataset()
        
        # Auto-detect format from file extension
        dataset_format = "parquet" if str(self.dataset_path).endswith(".parquet") else "json"
        self.dataset.load(self.dataset_path, format=dataset_format)
        
        self.train_dataset: Optional[ProteinDataset] = None
        self.val_dataset: Optional[ProteinDataset] = None
        self.test_dataset: Optional[ProteinDataset] = None

    @abstractmethod
    def split(self):
        """
        Split the dataset into train, validation, and test sets.
        """
        pass

    def _ensure_metadata(self, rec: ProteinRecord) -> dict:
        """Ensure rec.metadata exists and return it."""
        meta = getattr(rec, "metadata", None)
        if meta is None:
            rec.metadata = {}
            meta = rec.metadata
        return meta

    def _get_split_meta(self, rec: ProteinRecord) -> dict:
        """
        Return the metadata dict for this split type:
        rec.metadata["splits"][self.split_type.value]
        """
        meta = self._ensure_metadata(rec)
        splits = meta.setdefault("splits", {})
        return splits.setdefault(self.split_type.value, {})

    def _mark_split(self, dataset: ProteinDataset, split: Literal["train", "val", "test"]):
        """
        Mark all records in `dataset` as belonging to a given split
        for THIS split type only (namespaced under 'splits').
        """
        for rec in dataset.records.values():
            split_meta = self._get_split_meta(rec)
            split_meta["split"] = split


    def split_and_save(self, protein_ids: bool = True, annotations: bool = False, annotation_format: Literal["json", "cafa5", "pdbch"] = "json", sequences: bool = False):
        self.split()
        self.save(protein_ids, annotations, annotation_format, sequences)

    def save(self, protein_ids: bool = True, annotations: bool = False, annotation_format: Literal["json", "cafa5", "pdbch"] = "json", sequences: bool = False):
        """
        Save the split to a file. Proteins? annotations? sequences? 
        Files are organized by extension into subdirectories.
        Args:
            protein_ids (bool): Whether to save the protein IDs.
            annotations (bool): Whether to save the annotations.
            sequences (bool): Whether to save the sequences.
        """
        
        self.output_path = Path(self.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)


        def save_part(name: str, dataset: ProteinDataset):
            if protein_ids:
                dataset.save_protein_ids(self.output_path / f"{name}.txt")
            if annotations:
                if annotation_format == "json":
                    dataset.save(self.output_path  / f"{name}_annotations.json")
                elif annotation_format == "cafa5":
                    write_cafa5(dataset, str(self.output_path  / f"{name}_annotations.tsv"))
                elif annotation_format == "pdbch":
                    write_pdbch(dataset, str(self.output_path  / f"{name}_annotations.tsv"))
                else:
                    raise ValueError(f"Unsupported annotation format: {annotation_format}")
            if sequences:
                dataset.save_sequences_as_fasta(self.output_path / f"{name}_sequences.fasta")

        if self.train_dataset:
            save_part("train", self.train_dataset)
        if self.val_dataset:
            save_part("val", self.val_dataset)
        if self.test_dataset:
            save_part("test", self.test_dataset)
     

class RandomSplit(BaseSplit):
    """
    Random split of the dataset into train, validation, and test sets.
    
    Uses sklearn's train_test_split with a fixed random seed for reproducibility.
    """
    def __init__(self, dataset_path: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.RANDOM, dataset_path, output_path, test_ratio, val_ratio, seed)

    def split(self):
        """
        Split the dataset randomly into train, validation, and test sets.
        """
        all_ids = self.dataset.get_protein_ids()
        
        if len(all_ids) < 3:
            raise ValueError(f"Dataset too small to split: {len(all_ids)} proteins")
        
        # First split: separate test set
        if self.test_ratio > 0:
            train_val_ids, test_ids = train_test_split(
                all_ids,
                test_size=self.test_ratio,
                random_state=self.seed,
            )
        else:
            train_val_ids = all_ids
            test_ids = []
        
        # Second split: separate validation set from remaining
        if self.val_ratio > 0 and len(train_val_ids) > 1:
            # Adjust val_ratio relative to remaining data
            adjusted_val_ratio = self.val_ratio / (1 - self.test_ratio)
            train_ids, val_ids = train_test_split(
                train_val_ids,
                test_size=adjusted_val_ratio,
                random_state=self.seed,
            )
        else:
            train_ids = train_val_ids
            val_ids = []
        
        # Create filtered datasets
        self.train_dataset = self.dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset = self.dataset.filter_by_protein_ids(val_ids, inplace=False) if val_ids else ProteinDataset()
        self.test_dataset = self.dataset.filter_by_protein_ids(test_ids, inplace=False) if test_ids else ProteinDataset()
        
        # Mark split metadata
        self._mark_split(self.train_dataset, "train")
        self._mark_split(self.val_dataset, "val")
        self._mark_split(self.test_dataset, "test")
        
        logger.info(
            "[RandomSplit]\n"
            f"train: {len(self.train_dataset.records)}\n"
            f"val: {len(self.val_dataset.records)}\n"
            f"test: {len(self.test_dataset.records)}"
        )
    
class TemporalSplit(BaseSplit):
    """
    TemporalSplit performs a time-aware data split using two dataset releases.

    The first dataset (`dataset_path`) represents the previous release,
    and the second (`dataset_path_2`) is the more recent release.

    The splitting strategy is as follows:

    For every protein we compare its annotations at t₀ and t₁.

    * No-Knowledge (NK) brand-new UniProt IDs that acquire ≥ 1 EXP‐evidence
      annotation in any ontology between t₀→t₁.
    * Limited-Knowledge (LK) IDs that already had EXP evidence in one or two
      ontologies at t₀ but none in the evaluated ontology, and that gain at
      least one new EXP term in that ontology by t₁.
    * All other proteins (no new EXP evidence in the evaluated ontology) remain in
      the training pool.

    This reproduces the CAFA benchmark protocol: models train on everything known
    at t₀ and are evaluated only on genuinely *novel* evidence accumulated between
    t₀ and t₁.

    This allows evaluation on genuinely novel annotations, simulating real-world model deployment.
    After calling ``split()`` the following attributes are populated:

    * ``train_dataset``: training proteins (old release, no new terms in eval pool)
    * ``val_dataset``: random slice of train (controlled by val_ratio)
    * ``test_dataset``: union of NK + LK proteins from t₁ (new release)

    NK/LK details are stored under:

        rec.metadata["splits"]["temporal"] = {
            "partition": "train" | "val" | "test",
            "interval": "t0_t1"  # for test
            "is_nk": bool,
            "is_lk": bool,
            "nk_aspects": [...],
            "lk_aspects": [...],
        }

    This is compatible with the CSV flattener that creates columns like:
        temporal, temporal_partition, temporal_is_nk, temporal_nk_aspects_MFO, ...
    """

    EXP_CODES: ClassVar[set[str]] = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}          # EXP-class evidences
    ASPECTS: ClassVar[tuple[str, ...]] = ("MFO", "BPO", "CCO")
    
    def __init__(self, dataset_path: str, dataset_path_2: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):

        super().__init__(SplitType.TEMPORAL, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.dataset_2 = ProteinDataset()
        # Auto-detect format from file extension
        dataset_2_format = "parquet" if str(dataset_path_2).endswith(".parquet") else "json"
        self.dataset_2.load(Path(dataset_path_2), format=dataset_2_format)  # new release
        
        self.train_dataset = ProteinDataset()
        self.val_dataset = ProteinDataset()


    def _exp_terms_by_aspect(self,
                             records: dict[str, ProteinRecord]) -> dict[str, dict[str, set[str]]]:
        """
        Return  {uid -> {aspect -> {EXP GO terms}}}  for a release.

        """
        out: dict[str, dict[str, set[str]]] = {}
        for uid, rec in records.items():
            per_aspect: dict[str, set[str]] = {a: set() for a in self.ASPECTS}
            for ann in rec.go_annotations:
                # Skip annotations with None aspect or aspect not in our expected aspects
                if ann.aspect is None or ann.aspect not in self.ASPECTS:
                    continue
                if ann.evidence_code and any(code in self.EXP_CODES for code in ann.evidence_code):
                    per_aspect[ann.aspect].add(ann.term_id)
            out[uid] = per_aspect
        return out

    def _classify_interval(self,  prev_ds: ProteinDataset, new_ds: ProteinDataset):
        """
        Classify NK + LK between two releases (t₀ → t₁).

        prev_ds: release at t₀
        new_ds : release at t₁

        Returns
        -------
        interval_ds : ProteinDataset
            Union of NK + LK targets with records from new_ds.
        per_uid_info : dict[str, dict]
            uid -> {"is_nk", "is_lk", "nk_aspects", "lk_aspects"}
        NK_ids, LK_ids : set[str]
        nk_aspects, lk_aspects : dict[str, set[str]]
        """
        prev_ids = set(prev_ds.get_protein_ids())
        new_ids  = set(new_ds.get_protein_ids())

        exp_prev = self._exp_terms_by_aspect(prev_ds.records)
        exp_new  = self._exp_terms_by_aspect(new_ds.records)

        NK_ids: set[str] = set()
        LK_ids: set[str] = set()
        nk_aspects: dict[str, set[str]] = defaultdict(set)
        lk_aspects: dict[str, set[str]] = defaultdict(set)

        interval_ds = ProteinDataset()

        def _get_or_create(uid: str) -> ProteinRecord:
            if uid in interval_ds.records:
                return interval_ds.records[uid]
            rec = copy.deepcopy(new_ds.records[uid])
            interval_ds.add_record(rec)
            return rec

        for aspect in self.ASPECTS:
            # 1. brand-new proteins at t₁
            for uid in new_ids - prev_ids:
                if not exp_new[uid][aspect]:
                    continue
                rec = _get_or_create(uid)
                NK_ids.add(uid)
                nk_aspects[uid].add(aspect)

            # 2. proteins present at both t₀ and t₁
            for uid in new_ids & prev_ids:
                had_exp_here  = bool(exp_prev[uid][aspect])
                had_exp_other = any(
                    exp_prev[uid][a] for a in self.ASPECTS if a != aspect
                )
                gained_new = bool(
                    exp_new[uid][aspect] - exp_prev[uid][aspect]
                )
                if not gained_new:
                    continue

                if not had_exp_here and not had_exp_other:
                    # NK: no EXP anywhere at t₀, gains EXP in this aspect
                    rec = _get_or_create(uid)
                    NK_ids.add(uid)
                    nk_aspects[uid].add(aspect)

                elif not had_exp_here and had_exp_other:
                    # LK: EXP in other ontology(ies) at t₀, new EXP here
                    rec_full = new_ds.records[uid]
                    rec = _get_or_create(uid)

                    new_term_ids = exp_new[uid][aspect] - exp_prev[uid][aspect]
                    existing = {
                        (ann.aspect, ann.term_id, tuple(ann.evidence_code) if ann.evidence_code else ())
                        for ann in rec.go_annotations
                    }
                    for ann in rec_full.go_annotations:
                        # Convert evidence_code list to tuple for hashable key
                        evidence_tuple = tuple(ann.evidence_code) if ann.evidence_code else ()
                        key = (ann.aspect, ann.term_id, evidence_tuple)
                        if (
                            ann.aspect == aspect
                            and ann.evidence_code and any(code in self.EXP_CODES for code in ann.evidence_code)
                            and ann.term_id in new_term_ids
                            and key not in existing
                        ):
                            rec.go_annotations.append(copy.deepcopy(ann))

                    LK_ids.add(uid)
                    lk_aspects[uid].add(aspect)

        per_uid_info: dict[str, dict] = {}
        for uid in interval_ds.get_protein_ids():
            per_uid_info[uid] = {
                "is_nk": uid in NK_ids,
                "is_lk": uid in LK_ids,
                "nk_aspects": sorted(list(nk_aspects.get(uid, set()))),
                "lk_aspects": sorted(list(lk_aspects.get(uid, set()))),
            }

        return interval_ds, per_uid_info, NK_ids, LK_ids, nk_aspects, lk_aspects

    def split(self):
        """
        Populate `train_dataset`, `val_dataset`, `test_dataset` for t₀ → t₁.
        """
        # Classify NK+LK between t₀ (self.dataset) and t₁ (self.dataset_2)
        (
            test_ds,
            test_info,
            NK_ids,
            LK_ids,
            nk_aspects,
            lk_aspects,
        ) = self._classify_interval(self.dataset, self.dataset_2)

        self.test_dataset = test_ds

        # Train: t₀ proteins minus any NK/LK targets (if they exist at t₀)
        prev_ids = set(self.dataset.get_protein_ids())
        test_ids = set(test_info.keys())
        train_ids = list(prev_ids - test_ids)

        self.train_dataset = self.dataset.filter_by_protein_ids(train_ids, inplace=False)

        # Val: random slice of train
        if len(self.train_dataset.records) > 1 and self.val_ratio > 0:
            tr_ids, val_ids = train_test_split(
                self.train_dataset.get_protein_ids(),
                test_size=self.val_ratio,
                random_state=self.seed,
            )
            self.val_dataset = self.train_dataset.filter_by_protein_ids(val_ids, inplace=False)
            self.train_dataset = self.train_dataset.filter_by_protein_ids(tr_ids, inplace=False)
        else:
            self.val_dataset = ProteinDataset()

        # --- annotate metadata for THIS split only (temporal) ---

        # partition labels
        self._mark_split(self.train_dataset, "train")
        self._mark_split(self.val_dataset, "val")
        self._mark_split(self.test_dataset, "test")

        # NK/LK labels & aspects + interval tag
        for uid, rec in self.test_dataset.records.items():
            smeta = self._get_split_meta(rec)   # rec.metadata["splits"]["temporal"]
            smeta["interval"] = "t0_t1"
            smeta.update(test_info[uid])

        # Logging
        def _count_by_aspect(d: dict[str, set[str]], aspect: str) -> int:
            return sum(1 for _, aspects in d.items() if aspect in aspects)

        logger.info(
            "[TemporalSplit]\n"
            f"train: {len(self.train_dataset.records)}\n"
            f"val: {len(self.val_dataset.records)}\n"
            f"test_total (NK+LK): {len(self.test_dataset.records)}\n"
            f"NK_total: {len(NK_ids)} "
            f"(MFO={_count_by_aspect(nk_aspects,'MFO')}, "
            f"BPO={_count_by_aspect(nk_aspects,'BPO')}, "
            f"CCO={_count_by_aspect(nk_aspects,'CCO')})\n"
            f"LK_total: {len(LK_ids)} "
            f"(MFO={_count_by_aspect(lk_aspects,'MFO')}, "
            f"BPO={_count_by_aspect(lk_aspects,'BPO')}, "
            f"CCO={_count_by_aspect(lk_aspects,'CCO')})"
        )

class ThreeWayTemporalSplit(TemporalSplit):
    """
    Three-way temporal NK+LK split using three chronological dataset releases.

    Given three releases at t0, t1, t2:

    - val  = NK + LK proteins between t0 → t1 (records from dataset2)
    - test = NK + LK proteins between t1 → t2 (records from dataset3)
    - train = proteins from t0 (dataset1) EXCLUDING any protein that becomes
      an NK/LK target in either interval (val or test).

    Metadata is stored under rec.metadata["splits"]["temporal"], e.g.:

        {
            "partition": "val" | "test" | "train",
            "interval": "t0_t1" | "t1_t2",
            "is_nk": bool,          # only for val/test
            "is_lk": bool,
            "nk_aspects": [...],
            "lk_aspects": [...],
        }

    This class reuses NK/LK classification logic from TemporalSplit via
    TemporalSplit._classify_interval.
    """

    def __init__(
        self,
        dataset_path_1: str,
        dataset_path_2: str,
        dataset_path_3: str,
        output_path: Optional[str] = None,
        seed: int = 42,
    ):
        # Use TemporalSplit's __init__ to wire t0 (dataset_path_1) and t1 (dataset_path_2)
        # test_ratio/val_ratio are not used here, so we pass 0.0 for clarity.
        super().__init__(
            dataset_path=dataset_path_1,
            dataset_path_2=dataset_path_2,
            output_path=output_path,
            test_ratio=0.0,
            val_ratio=0.0,
            seed=seed,
        )

        # For clarity: t0, t1 aliases
        self.dataset_1 = self.dataset      # t0
        self.dataset_2 = self.dataset_2    # t1 (already loaded by TemporalSplit)

        # t2: new release
        self.dataset_3 = ProteinDataset()
        # Auto-detect format from file extension
        dataset_3_format = "parquet" if str(dataset_path_3).endswith(".parquet") else "json"
        self.dataset_3.load(Path(dataset_path_3), format=dataset_3_format)

        # Explicitly reset outputs
        self.train_dataset = ProteinDataset()
        self.val_dataset   = ProteinDataset()
        self.test_dataset  = ProteinDataset()

    def split(self):
        """
        Build train, val, test with NK + LK semantics across 3 timepoints:

        - val  = NK + LK between dataset1 (t0) and dataset2 (t1)
        - test = NK + LK between dataset2 (t1) and dataset3 (t2)
        - train = dataset1 proteins minus any NK/LK targets that appear in
          val or test (if they exist at t0).
        """
        # t0 → t1 : validation NK+LK
        (
            val_ds,
            val_info,
            val_NK_ids,
            val_LK_ids,
            val_nk_aspects,
            val_lk_aspects,
        ) = self._classify_interval(self.dataset_1, self.dataset_2)

        # t1 → t2 : test NK+LK
        (
            test_ds,
            test_info,
            test_NK_ids,
            test_LK_ids,
            test_nk_aspects,
            test_lk_aspects,
        ) = self._classify_interval(self.dataset_2, self.dataset_3)

        self.val_dataset  = val_ds
        self.test_dataset = test_ds

        # train: t0 proteins minus any NK/LK targets (val+test) that exist at t0
        ids_1 = set(self.dataset_1.get_protein_ids())
        eval_ids = set(val_info.keys()) | set(test_info.keys())
        train_ids = list(ids_1 - eval_ids)
        self.train_dataset = self.dataset_1.filter_by_protein_ids(train_ids, inplace=False)

        # --- annotate metadata under "temporal" ---

        # partition labels
        self._mark_split(self.train_dataset, "train")
        self._mark_split(self.val_dataset, "val")
        self._mark_split(self.test_dataset, "test")

        # val NK+LK (t0→t1)
        for uid, rec in self.val_dataset.records.items():
            smeta = self._get_split_meta(rec)      # rec.metadata["splits"]["temporal"]
            smeta["interval"] = "t0_t1"
            smeta.update(val_info[uid])            # is_nk, is_lk, nk_aspects, lk_aspects

        # test NK+LK (t1→t2)
        for uid, rec in self.test_dataset.records.items():
            smeta = self._get_split_meta(rec)
            smeta["interval"] = "t1_t2"
            smeta.update(test_info[uid])

        # Logging helpers
        def _count_by_aspect(d: dict[str, set[str]], aspect: str) -> int:
            return sum(1 for _, aspects in d.items() if aspect in aspects)

        logger.info(
            "[ThreeWayTemporalSplit]\n"
            f"train (t0): {len(self.train_dataset.records)}\n"
            f"val NK+LK (t0→t1): {len(self.val_dataset.records)} "
            f"(NK={len(val_NK_ids)}, LK={len(val_LK_ids)}, "
            f"NK_MFO={_count_by_aspect(val_nk_aspects,'MFO')}, "
            f"NK_BPO={_count_by_aspect(val_nk_aspects,'BPO')}, "
            f"NK_CCO={_count_by_aspect(val_nk_aspects,'CCO')}, "
            f"LK_MFO={_count_by_aspect(val_lk_aspects,'MFO')}, "
            f"LK_BPO={_count_by_aspect(val_lk_aspects,'BPO')}, "
            f"LK_CCO={_count_by_aspect(val_lk_aspects,'CCO')})\n"
            f"test NK+LK (t1→t2): {len(self.test_dataset.records)} "
            f"(NK={len(test_NK_ids)}, LK={len(test_LK_ids)}, "
            f"NK_MFO={_count_by_aspect(test_nk_aspects,'MFO')}, "
            f"NK_BPO={_count_by_aspect(test_nk_aspects,'BPO')}, "
            f"NK_CCO={_count_by_aspect(test_nk_aspects,'CCO')}, "
            f"LK_MFO={_count_by_aspect(test_lk_aspects,'MFO')}, "
            f"LK_BPO={_count_by_aspect(test_lk_aspects,'BPO')}, "
            f"LK_CCO={_count_by_aspect(test_lk_aspects,'CCO')})"
        )


class SpeciesSplit(BaseSplit):
    """
    Split the dataset based on species. 
    Takes a dataset and splits it based on the species of the proteins.
    The split is based on the species of the proteins.
    The species is based on the taxon_id of the proteins.
    Should support train/test same species. 
    Should support train/test different species.

    """
    def __init__(self, species: str, dataset_path: str, output_path: Optional[str] = None, test_species: List[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):

        super().__init__(SplitType.SPECIES, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.species = species
        self.test_species = test_species
        if self.test_species is not None and not isinstance(self.test_species, (str, list)):
            raise ValueError(f"Test species must be a string or a list of strings. Got {type(self.test_species)}")

    def split(self):
        if not self.test_species:
            self.dataset.filter_by_species(self.species)
            # Create a temporary file to save the filtered dataset
            temp_path = self.output_path / "temp_filtered.json"
            self.dataset.save(temp_path)
            split = RandomSplit(temp_path, self.output_path, self.test_ratio, self.val_ratio, self.seed)
            split.split()
            self.train_dataset = split.train_dataset
            self.val_dataset = split.val_dataset
            self.test_datasets = {"test": split.test_dataset}
        else:
            self.train_dataset = self.dataset.filter_by_species(self.species, inplace=False)
            self.test_datasets = {}
            if isinstance(self.test_species, str):
                self.test_datasets["test"] = self.dataset.filter_by_species(self.test_species, inplace=False)
            elif isinstance(self.test_species, list):
                for species in self.test_species:
                    self.test_datasets[species] = self.dataset.filter_by_species(species, inplace=False)
                    # Create a temporary file to save the train dataset
                    temp_path = self.output_path / "temp_train.json"
                    self.train_dataset.save(temp_path)
                    split = RandomSplit(temp_path, self.output_path, self.test_ratio, self.val_ratio, self.seed)
                    split.split()
                    split.save()
            else:   
                raise ValueError(f"Test species must be a string or a list of strings. Got {type(self.test_species)}")

            # TODO: split train into train and val: random, similarity, check related work. 
            raise NotImplementedError("Species split is not implemented yet.")
    
class SequenceSimilaritySplit(BaseSplit):
    """
    Split dataset by sequence similarity at multiple thresholds.
    
    Creates separate test sets for each threshold where test proteins have
    < threshold similarity to all train proteins.
    
    Example:
        thresholds = [0.4, 0.6, 0.9]
        → train.txt: training proteins
        → val.txt: validation proteins
        → test_0.4.txt: proteins with <40% identity to train
        → test_0.6.txt: proteins with <60% identity to train  
        → test_0.9.txt: proteins with <90% identity to train
    """

    def __init__(self, thresholds: List[float], dataset_path: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.SEQUENCE_SIMILARITY, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.thresholds = thresholds
        
    def split(self):
        """
        Split the dataset based on sequence similarity.
        """
        logger.info(f"Splitting dataset based on sequence similarity with thresholds {self.thresholds}")
        max_thresh = max(self.thresholds)
        logger.info(f"Using max threshold {max_thresh} for main clustering")

        sequences = self.dataset.get_sequences()
        ids = list(sequences.keys())
        pdb2cluster, cluster2pdb = cdhit_wrapper(
            ids, [sequences[i] for i in ids], threshold=max_thresh, n_jobs=8
        )

        # Include ALL clusters (multi-member AND singletons)
        multi_member_clusters = [c for c in cluster2pdb.values() if len(c) > 1]
        singleton_clusters = [[uid] for uid in ids if pdb2cluster.get(uid) is not None and len(cluster2pdb.get(pdb2cluster[uid], [])) == 1]
        all_clusters = multi_member_clusters + singleton_clusters
        
        logger.info(
            f"Clustering stats: {len(multi_member_clusters)} multi-member clusters, "
            f"{len(singleton_clusters)} singletons, total {len(all_clusters)} clusters"
        )

        if len(all_clusters) < 3:
            raise ValueError(
                "Not enough clusters to perform a train/val/test split. "
                "Try with more data or adjust CD-HIT threshold."
            )

        # Split ALL clusters
        train_clusters, valtest_clusters = train_test_split(
            all_clusters,
            test_size=self.test_ratio + self.val_ratio,
            random_state=self.seed,
        )
        val_clusters, test_clusters = train_test_split(
            valtest_clusters,
            test_size=self.test_ratio / (self.test_ratio + self.val_ratio),
            random_state=self.seed,
        )

        # Flatten cluster lists to get protein IDs
        train_ids = [id_ for cluster in train_clusters for id_ in cluster]
        val_ids = [id_ for cluster in val_clusters for id_ in cluster]
        base_test_ids = [id_ for cluster in test_clusters for id_ in cluster]

        self.train_dataset = self.dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset = self.dataset.filter_by_protein_ids(val_ids, inplace=False)
        base_test_ds = self.dataset.filter_by_protein_ids(base_test_ids, inplace=False)

        # For each threshold, filter test proteins that are DISSIMILAR to train
        train_seqs = self.train_dataset.get_sequences()
        test_seqs = base_test_ds.get_sequences()
        
        # Map: uid -> lowest threshold at which it qualifies (i.e., < threshold similarity to train)
        uid_to_min_threshold: dict[str, float] = {}
        
        # Process thresholds from LOWEST to HIGHEST
        sorted_thresholds = sorted(self.thresholds)
        
        for t in sorted_thresholds:
            logger.info(f"Filtering test proteins with sequence similarity < {t} to train proteins")
            
            # Get proteins dissimilar to train at this threshold
            filtered_ids = filter_by_similarity(
                train_seqs,
                test_seqs,
                threshold=t,
                n_jobs=8,
            )
            
            # Record the LOWEST threshold each protein qualifies for
            for uid in filtered_ids:
                if uid not in uid_to_min_threshold:
                    uid_to_min_threshold[uid] = t

        # Build test datasets per threshold
        # A protein qualifies for threshold T if its min_threshold <= T
        self.test_datasets_by_threshold = {}
        
        for t in sorted_thresholds:
            ids_t = [uid for uid, min_t in uid_to_min_threshold.items() if min_t <= t]
            self.test_datasets_by_threshold[t] = self.dataset.filter_by_protein_ids(ids_t, inplace=False)

        # Main test dataset uses ALL test proteins (union of all thresholds)
        all_test_ids = list(uid_to_min_threshold.keys()) 
        self.test_dataset = self.dataset.filter_by_protein_ids(all_test_ids, inplace=False)

        # --- Annotate metadata ---
        self._mark_split(self.train_dataset, "train")
        self._mark_split(self.val_dataset, "val")
        self._mark_split(self.test_dataset, "test")
        
        # Annotate all test proteins (those that qualified for at least one threshold)
        for uid, min_t in uid_to_min_threshold.items():
            rec = self.test_dataset.get_protein_record(uid)
            if rec is None:
                continue
            split_meta = self._get_split_meta(rec)
            # Store all thresholds this protein qualifies for
            split_meta["thresholds"] = [t for t in sorted_thresholds if min_t <= t]
            split_meta["min_threshold"] = min_t
            split_meta["max_threshold"] = max_thresh

        logger.info(
            "[SequenceSimilaritySplit]\n"
            f"train: {len(self.train_dataset.records)}\n"
            f"val: {len(self.val_dataset.records)}\n"
            f"test_total: {len(self.test_dataset.records)}\n"
            f"Threshold breakdown: {', '.join(f'{t}: {len(self.test_datasets_by_threshold[t].records)}' for t in sorted_thresholds)}\n"
            f"total proteins: {len(self.train_dataset.records) + len(self.val_dataset.records) + len(self.test_dataset.records)}"
        )


class StructuralSimilaritySplit(BaseSplit):
    """
    Split the dataset based on structural similarity using Foldseek.
    
    NEW ALGORITHM:
    1. Compute all-vs-all structural similarity (LDDT scores) using Foldseek.
    2. Build clusters at max_threshold: proteins with similarity ≥ max_threshold go into the same cluster.
    3. Split clusters (not individual proteins) into train/val/test, ensuring no cluster is split across sets.
    4. For each lower threshold (e.g., 0.4, 0.5, 0.7), filter train proteins to keep only those
       with max similarity < threshold to other train proteins.
    5. Test proteins are NEVER similar ≥ max_threshold to any train protein.
    """
    
    def __init__(
        self,
        thresholds: List[float],
        dataset_path: str,
        output_path: Optional[str] = None,
        test_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42
    ):
        super().__init__(
            SplitType.STRUCTURAL_SIMILARITY,
            dataset_path,
            output_path,
            test_ratio,
            val_ratio,
            seed
        )
        self.thresholds = sorted(thresholds)  # e.g., [0.4, 0.5, 0.7, 0.9]
        self.max_threshold = max(self.thresholds)
    
    def split(self):
        """
        Main split logic:
        1. Check Foldseek installation.
        2. Collect structure files.
        3. Compute all-vs-all similarities (once).
        4. Build clusters at max_threshold.
        5. Split clusters into train/val/test.
        6. For each threshold, filter train proteins.
        7. Assign metadata and save.
        """
        from profuse.data.structural_utils import check_foldseek
        import shutil

        check_foldseek()
        
        logger.info(f"[StructuralSimilaritySplit] Starting split with thresholds: {self.thresholds}")
        logger.info(f"[StructuralSimilaritySplit] Max threshold for clustering: {self.max_threshold}")
        
        # Step 1: Locate structure files
        dataset_root = self.dataset_path.parent
        structures_dir = dataset_root / "structures"
        if not structures_dir.exists():
            raise ValueError(f"Structures directory not found: {structures_dir}")
        
        path_dict = self._collect_structure_paths(structures_dir)
        if not path_dict:
            raise ValueError("No structure files found in dataset")
        
        all_protein_ids = list(path_dict.keys())
        logger.info(f"[StructuralSimilaritySplit] Found {len(all_protein_ids)} proteins with structures")
        
        # Step 2: Compute all-vs-all similarities
        tmp_dir = self.output_path / "foldseek_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            raw_similarities = self._compute_all_similarities(path_dict, tmp_dir)
            logger.info(f"[StructuralSimilaritySplit] Computed {len(raw_similarities)} pairwise similarities")
            
            # Step 3: Build clusters at max_threshold
            clusters = self._build_clusters(all_protein_ids, raw_similarities, self.max_threshold)
            logger.info(f"[StructuralSimilaritySplit] Created {len(clusters)} clusters at threshold {self.max_threshold}")
            
            # Step 4: Split clusters into train/val/test
            train_clusters, val_clusters, test_clusters = self._split_clusters(
                clusters, self.test_ratio, self.val_ratio
            )
            
            train_ids_base = [uid for cluster in train_clusters for uid in cluster]
            val_ids_base = [uid for cluster in val_clusters for uid in cluster]
            test_ids_base = [uid for cluster in test_clusters for uid in cluster]
            
            logger.info(f"[StructuralSimilaritySplit] Base split: train={len(train_ids_base)}, "
                       f"val={len(val_ids_base)}, test={len(test_ids_base)}")
            
            # Step 5: Verify train-test dissimilarity at max_threshold
            self._verify_train_test_dissimilarity(train_ids_base, test_ids_base, raw_similarities, self.max_threshold)
            
            # Step 6: For each threshold, filter TEST proteins
            # Test proteins must have similarity < threshold to ALL train proteins
            test_by_threshold: Dict[float, Set[str]] = {t: set() for t in self.thresholds}

            train_set = set(train_ids_base)
            for test_uid in test_ids_base:
                for t in self.thresholds:
                    max_sim_to_train = 0.0
                    for train_uid in train_set:
                        sim1 = raw_similarities.get((test_uid, train_uid), 0.0)
                        sim2 = raw_similarities.get((train_uid, test_uid), 0.0)
                        max_sim = max(sim1, sim2)
                        if max_sim > max_sim_to_train:
                            max_sim_to_train = max_sim
                    
                    # Add the test protein if max similarity < threshold
                    if max_sim_to_train < t:
                        test_by_threshold[t].add(test_uid)
            
            # Step 7: Create datasets (train is always base, test varies by threshold)
            self.train_dataset = self.dataset.filter_by_protein_ids(train_ids_base, inplace=False)
            self.val_dataset = self.dataset.filter_by_protein_ids(val_ids_base, inplace=False)
            self.test_dataset = self.dataset.filter_by_protein_ids(test_ids_base, inplace=False)
            
            # Mark split metadata
            self._mark_split(self.train_dataset, "train")
            self._mark_split(self.val_dataset, "val")
            self._mark_split(self.test_dataset, "test")

            # Test proteins: mark which thresholds they satisfy
            for uid, rec in self.test_dataset.records.items():
                split_meta = self._get_split_meta(rec)
                # Which thresholds does this test protein satisfy?
                satisfied = [t for t in self.thresholds if uid in test_by_threshold[t]]
                split_meta["thresholds"] = satisfied
                split_meta["max_threshold"] = self.max_threshold
                split_meta["min_threshold"] = min(satisfied) if satisfied else None

            logger.info("[StructuralSimilaritySplit] Split completed successfully!")
            
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
                logger.info(f"[StructuralSimilaritySplit] Cleaned up temporary directory: {tmp_dir}")
    
    # -------------------------------------------------------------------------
    # Helper methods
    # -------------------------------------------------------------------------
    
    def _collect_structure_paths(self, structures_dir: Path) -> Dict[str, Path]:
        """
        Collect structure file paths for proteins in the dataset.
        
        Returns:
            Dict[uid -> structure_file_path]
        """
        path_dict = {}
        for uid, record in self.dataset.records.items():
            if not record.structures:
                continue
            for struct_info in record.structures.values():
                struct_id = struct_info.structure_id.split('_')[0]
                for ext in ['.pdb', '.cif', '.mmcif']:
                    struct_path = structures_dir / f"{struct_id}{ext}"
                    if struct_path.exists():
                        path_dict[uid] = struct_path
                        break
                if uid in path_dict:
                    break
        return path_dict
    
    def _compute_all_similarities(
        self,
        path_dict: Dict[str, Path],
        tmp_dir: Path
    ) -> Dict[Tuple[str, str], float]:
        """
        Compute all-vs-all structural similarities using Foldseek.
        
        Returns:
            Dict[(protein1, protein2) -> LDDT score]
        """
        import subprocess

        structures_dir = self.dataset_path.parent / "structures"
        db_path = tmp_dir / "all_structures_db"
        
        # Create database
        self._foldseek_create_database(structures_dir, db_path)
        
        # Run Foldseek search (use lowest threshold to get all pairs)
        min_thresh = min(self.thresholds)
        result_path = tmp_dir / "all_similarities.m8"
        
        cmd = [
            'foldseek', 'easy-search',
            str(structures_dir), str(structures_dir),
            str(result_path), str(tmp_dir),
            '--threads', '8',
            '--format-mode', '4',
            '--lddt-threshold', str(min_thresh),
            '-e', 'inf',
            '--min-seq-id', '0.0',
            '-c', '0.0',
            '--alignment-type', '1',
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Foldseek search failed: {e.stderr}")
        
        # Parse results
        raw_similarities: Dict[Tuple[str, str], float] = {}
        if result_path.exists():
            with open(result_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) < 13:
                        continue
                    query = self._clean_structure_id(parts[0])
                    target = self._clean_structure_id(parts[1])
                    try:
                        lddt = float(parts[12])  # LDDT is column 13 (index 12)
                    except (ValueError, IndexError):
                        continue
                    if query not in path_dict or target not in path_dict:
                        continue
                    if query != target:
                        raw_similarities[(query, target)] = lddt
                        raw_similarities[(target, query)] = lddt
        
        return raw_similarities
    
    def _foldseek_create_database(self, structures_dir: Path, db_path: Path):
        """Create Foldseek database from structure files."""
        import subprocess

        db_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = ['foldseek', 'createdb', str(structures_dir), str(db_path)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to create Foldseek database: {e.stderr}")
    
    def _clean_structure_id(self, structure_id: str) -> str:
        """Extract clean protein ID from structure filename."""
        return structure_id.split('.pdb')[0].split('.cif')[0].split('.mmcif')[0].split('_')[0]
    
    def _build_clusters(
        self,
        all_ids: List[str],
        raw_similarities: Dict[Tuple[str, str], float],
        threshold: float
    ) -> List[List[str]]:
        """
        Build clusters using Union-Find (disjoint set).
        Proteins with similarity ≥ threshold are in the same cluster.
        
        Returns:
            List of clusters (each cluster is a list of protein IDs)
        """
        parent = {uid: uid for uid in all_ids}
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
        
        # Union proteins with similarity ≥ threshold
        for (p1, p2), score in raw_similarities.items():
            if score >= threshold:
                union(p1, p2)
        
        # Group by root
        clusters_dict: Dict[str, List[str]] = defaultdict(list)
        for uid in all_ids:
            root = find(uid)
            clusters_dict[root].append(uid)
        
        clusters = list(clusters_dict.values())
        return clusters
    
    def _split_clusters(
        self,
        clusters: List[List[str]],
        test_ratio: float,
        val_ratio: float
    ) -> Tuple[List[List[str]], List[List[str]], List[List[str]]]:
        """
        Split clusters into train/val/test.
        
        Strategy:
        - Sort clusters by size (smaller first) to balance class distribution.
        - Greedily assign clusters to sets to meet target ratios.
        
        Returns:
            (train_clusters, val_clusters, test_clusters)
        """
        import random
        random.seed(self.seed)
        
        total_proteins = sum(len(c) for c in clusters)
        target_test = int(total_proteins * test_ratio)
        target_val = int(total_proteins * val_ratio)
        target_train = total_proteins - target_test - target_val
        
        # Sort clusters by size (smaller first)
        clusters_sorted = sorted(clusters, key=len)
        
        train_clusters = []
        val_clusters = []
        test_clusters = []
        
        train_count = 0
        val_count = 0
        test_count = 0
        
        for cluster in clusters_sorted:
            cluster_size = len(cluster)
            # Decide which set needs this cluster most
            if test_count < target_test:
                test_clusters.append(cluster)
                test_count += cluster_size
            elif val_count < target_val:
                val_clusters.append(cluster)
                val_count += cluster_size
            else:
                train_clusters.append(cluster)
                train_count += cluster_size
        
        logger.info(f"[_split_clusters] Assigned {len(train_clusters)} clusters to train, "
                   f"{len(val_clusters)} to val, {len(test_clusters)} to test")
        
        return train_clusters, val_clusters, test_clusters
    
    def _verify_train_test_dissimilarity(
        self,
        train_ids: List[str],
        test_ids: List[str],
        raw_similarities: Dict[Tuple[str, str], float],
        max_threshold: float
    ):
        """
        Verify that no test protein is similar ≥ max_threshold to any train protein.
        Raises AssertionError if violation found.
        """
        train_set = set(train_ids)
        violations = []
        for test_uid in test_ids:
            for train_uid in train_set:
                sim1 = raw_similarities.get((test_uid, train_uid), 0.0)
                sim2 = raw_similarities.get((train_uid, test_uid), 0.0)
                max_sim = max(sim1, sim2)
                if max_sim >= max_threshold:
                    violations.append((test_uid, train_uid, max_sim))
        
        if violations:
            logger.error(f"❌ CRITICAL: {len(violations)} test proteins are similar ≥ {max_threshold} to train!")
            for test_uid, train_uid, sim in violations[:5]:
                logger.error(f"  Test {test_uid} ~ Train {train_uid}: {sim:.3f}")
            raise AssertionError(f"Train-test similarity violation at threshold {max_threshold}")
        else:
            logger.info(f"✅ Verified: All test proteins have similarity < {max_threshold} to all train proteins")
    
    def _filter_train_by_threshold(
        self,
        train_ids_base: List[str],
        raw_similarities: Dict[Tuple[str, str], float],
        threshold: float
    ) -> List[str]:
        """
        Filter train proteins to keep only those with max intra-train similarity < threshold.
        
        This makes the train set "stricter" for lower thresholds.
        For example, if threshold=0.4, only keep proteins whose max similarity to other train proteins <0.4.
        
        Returns:
            List of protein IDs that satisfy the threshold constraint.
        """
        filtered_train = []
        train_set = set(train_ids_base)
        
        for uid in train_ids_base:
            max_sim_to_train = 0.0
            for other_uid in train_set:
                if uid == other_uid:
                    continue
                sim1 = raw_similarities.get((uid, other_uid), 0.0)
                sim2 = raw_similarities.get((other_uid, uid), 0.0)
                max_sim = max(sim1, sim2)
                if max_sim > max_sim_to_train:
                    max_sim_to_train = max_sim
            
            # Keep if max similarity < threshold
            if max_sim_to_train < threshold:
                filtered_train.append(uid)
        
        return filtered_train

def compare_protein_structures(
    protein_id_1: str,
    protein_id_2: str,
    structures_dir: Path,
    dataset_path: Optional[Path] = None,
    tmp_dir: Optional[Path] = None,
    cleanup: bool = True
) -> Dict[str, Any]:
    """
    Compare structural similarity between two proteins using Foldseek.
    
    Supports both direct PDB IDs and UniProt IDs (when dataset_path is provided).
    
    Args:
        protein_id_1: First protein ID (UniProt or PDB)
        protein_id_2: Second protein ID (UniProt or PDB)
        structures_dir: Directory containing structure files (.pdb, .cif, .mmcif)
        dataset_path: Path to dataset JSON/parquet (required for UniProt ID lookup)
        tmp_dir: Temporary directory for Foldseek output (auto-created if None)
        cleanup: Whether to delete temporary files after comparison
    
    Returns:
        Dict containing LDDT score and other metrics
    """
    import subprocess
    import shutil
    from pathlib import Path

    structures_dir = Path(structures_dir)
    
    # Load dataset if UniProt IDs are used
    uid_to_struct: Dict[str, Path] = {}
    if dataset_path:
        dataset = ProteinDataset()
        dataset_format = "parquet" if str(dataset_path).endswith(".parquet") else "json"
        dataset.load(Path(dataset_path), format=dataset_format)
        
        for uid, record in dataset.records.items():
            if not record.structures:
                continue
            
            for struct_info in record.structures.values():
                struct_id = struct_info.structure_id.split('_')[0]
                
                for ext in ['.pdb', '.cif', '.mmcif']:
                    struct_path = structures_dir / f"{struct_id}{ext}"
                    if struct_path.exists():
                        uid_to_struct[uid] = struct_path
                        break
                
                if uid in uid_to_struct:
                    break
        
        logger.info(f"Loaded {len(uid_to_struct)} protein-structure mappings from dataset")

    def find_structure(protein_id: str) -> Optional[Path]:
        if protein_id in uid_to_struct:
            return uid_to_struct[protein_id]
        
        for ext in ['.pdb', '.cif', '.mmcif']:
            base_id = protein_id.split('_')[0]
            path = structures_dir / f"{base_id}{ext}"
            if path.exists():
                return path
            path = structures_dir / f"{protein_id}{ext}"
            if path.exists():
                return path
        return None

    struct1 = find_structure(protein_id_1)
    struct2 = find_structure(protein_id_2)

    if not struct1:
        raise FileNotFoundError(
            f"Structure file not found for {protein_id_1} in {structures_dir}"
        )
    
    if not struct2:
        raise FileNotFoundError(
            f"Structure file not found for {protein_id_2} in {structures_dir}"
        )

    logger.info(f"Comparing structures:")
    logger.info(f"  {protein_id_1}: {struct1}")
    logger.info(f"  {protein_id_2}: {struct2}")

    if tmp_dir is None:
        tmp_dir = Path(f"./foldseek_compare_{protein_id_1}_{protein_id_2}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        db1 = tmp_dir / "db1"
        db2 = tmp_dir / "db2"
        aln_path = tmp_dir / "aln"
        result_path = tmp_dir / "result.m8"
        
        # Create databases
        subprocess.run(
            ['foldseek', 'createdb', str(struct1), str(db1)],
            check=True, capture_output=True, text=True
        )
        
        subprocess.run(
            ['foldseek', 'createdb', str(struct2), str(db2)],
            check=True, capture_output=True, text=True
        )
        
        # Run alignment (NO --format-mode here!)
        cmd = [
            'foldseek', 'search',
            str(db1), str(db2),
            str(aln_path), str(tmp_dir),
            '-a', 
            '--exhaustive-search', '1',
            '-e', 'inf',
            '--max-seqs', '1'
        ]
        
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        # Convert to readable format WITH --format-mode
        # Format: query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,lddt
        subprocess.run(
            ['foldseek', 'convertalis',
             str(db1), str(db2), str(aln_path), str(result_path),
             '--format-output', 'query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,lddt'
            ],
            check=True, capture_output=True, text=True
        )
        
        result = {
            "protein_1": protein_id_1,
            "protein_2": protein_id_2,
            "structure_1": str(struct1),
            "structure_2": str(struct2),
            "lddt": None,
            "tmscore": None,
            "rmsd": None,
            "seq_identity": None,
            "alignment_length": None
        }
        
        if result_path.exists():
            with open(result_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 13:
                        result["seq_identity"] = float(parts[2])
                        result["alignment_length"] = int(parts[3])
                        result["lddt"] = float(parts[12])  # LDDT is column 13 (index 12)
                        break
        
        # Log results
        logger.info("=" * 60)
        logger.info(f"Structural Similarity: {protein_id_1} vs {protein_id_2}")
        logger.info("=" * 60)
        logger.info(f"LDDT Score:       {result['lddt']:.3f}" if result['lddt'] else "LDDT Score:       N/A")
        logger.info(f"Sequence Identity: {result['seq_identity']:.1f}%" if result['seq_identity'] else "Sequence Identity: N/A")
        logger.info(f"Alignment Length:  {result['alignment_length']}" if result['alignment_length'] else "Alignment Length:  N/A")
        logger.info("=" * 60)
        
        if result['lddt']:
            lddt = result['lddt']
            if lddt >= 0.9:
                interpretation = "Very High (almost identical structures)"
            elif lddt >= 0.7:
                interpretation = "High (very similar structures)"
            elif lddt >= 0.5:
                interpretation = "Medium (similar fold)"
            elif lddt >= 0.3:
                interpretation = "Low (some similarity)"
            else:
                interpretation = "Very Low (different structures)"
            
            logger.info(f"Interpretation:   {interpretation}")
            logger.info("=" * 60)
        
        return result
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Foldseek comparison failed: {e.stderr}")
        raise RuntimeError(f"Failed to compare structures: {e.stderr}")

    finally:
        if cleanup and tmp_dir.exists():
            shutil.rmtree(tmp_dir)
            logger.info(f"Cleaned up temporary directory: {tmp_dir}")


if __name__ == "__main__":
    from pathlib import Path
    
    # UniProt ID comparison (dataset-based)
    result = compare_protein_structures(
        "Q9UIK4",  # UniProt ID 1
        "Q6V4H0",  # UniProt ID 2
        structures_dir=Path("p1"),
        dataset_path=Path("p2")
    )

    print(f"\nLDDT: {result['lddt']:.3f}" if result['lddt'] else "\nNo LDDT score available")