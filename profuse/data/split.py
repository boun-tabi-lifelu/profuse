import logging
from pathlib import Path
import pandas as pd
from typing import Optional, ClassVar
from enum import Enum
from abc import ABC, abstractmethod
from typing import List, Literal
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
        
        # Main test dataset uses the LOWEST threshold (most restrictive)
        self.test_dataset = self.test_datasets_by_threshold[min(self.thresholds)]
        
        # --- Annotate metadata ---
        self._mark_split(self.train_dataset, "train")
        self._mark_split(self.val_dataset, "val")
        
        # Annotate all test proteins (those that qualified for at least one threshold)
        for uid, min_t in uid_to_min_threshold.items():
            rec = self.dataset.get_protein_record(uid)
            if rec is None:
                continue
            split_meta = self._get_split_meta(rec)
            split_meta["split"] = "test"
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

    def save(self, protein_ids: bool = True, annotations: bool = False, annotation_format: Literal["json", "cafa5", "pdbch"] = "json", sequences: bool = False):
        """
        Save the split to files. Creates separate test files for each threshold.
        
        Output files:
            - train.txt, val.txt
            - test_0.4.txt, test_0.6.txt, test_0.9.txt (one per threshold)
            - Optionally: *_annotations.tsv, *_sequences.fasta
        """
        self.output_path = Path(self.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        def save_part(name: str, dataset: ProteinDataset):
            if protein_ids:
                dataset.save_protein_ids(self.output_path / f"{name}.txt")
            if annotations:
                if annotation_format == "json":
                    dataset.save(self.output_path / f"{name}_annotations.json")
                elif annotation_format == "cafa5":
                    write_cafa5(dataset, str(self.output_path / f"{name}_annotations.tsv"))
                elif annotation_format == "pdbch":
                    write_pdbch(dataset, str(self.output_path / f"{name}_annotations.tsv"))
                else:
                    raise ValueError(f"Unsupported annotation format: {annotation_format}")
            if sequences:
                dataset.save_sequences_as_fasta(self.output_path / f"{name}_sequences.fasta")

        # Save train and val
        if self.train_dataset:
            save_part("train", self.train_dataset)
        if self.val_dataset:
            save_part("val", self.val_dataset)
        
        # Save test datasets for each threshold
        for threshold, test_ds in self.test_datasets_by_threshold.items():
            # Format threshold to avoid decimal issues (0.4 -> "0.4", 0.95 -> "0.95")
            threshold_str = f"{threshold:.2f}".rstrip('0').rstrip('.')
            save_part(f"test_{threshold_str}", test_ds)
        
        logger.info(f"Saved split files to {self.output_path}")
        logger.info(f"Created test files: {', '.join(f'test_{t:.2f}.txt'.rstrip('0').rstrip('.') + '.txt' for t in self.test_datasets_by_threshold.keys())}")

class StructuralSimilaritySplit(BaseSplit):
    """
    Split the dataset based on structural similarity.
    Takes a dataset and splits it based on the structural similarity of the proteins.
    The split is based on the structural similarity of the proteins.
    The structural similarity is based on the structural similarity of the proteins.
    """
    def __init__(self, thresholds: List[float], dataset_path: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):

        super().__init__(SplitType.STRUCTURAL_SIMILARITY, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.thresholds = thresholds
    def split(self):
        raise NotImplementedError("Structural similarity split is not implemented yet.")
