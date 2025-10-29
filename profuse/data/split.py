import logging
from pathlib import Path
import pandas as pd
from typing import Optional, ClassVar
from enum import Enum
from abc import ABC, abstractmethod
from typing import List, Literal
from sklearn.model_selection import train_test_split
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.io.cafa5 import write_cafa5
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
        self.dataset.load(self.dataset_path)
        self.train_dataset = None
        self.test_datasets = {}
        self.val_dataset = None
 

    @abstractmethod
    def split(self):
        """
        Split the dataset into train, validation, and test sets.
        """
        pass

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
        # TODO: decide on the annotation save format. json, cafa5, pdbch, etc. 
        self.output_path = Path(self.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Create subdirectories for different file types
        protein_ids_dir = self.output_path / "protein_ids"
        annotations_dir = self.output_path / "annotations"
        sequences_dir = self.output_path / "sequences"
        
        if protein_ids:
            protein_ids_dir.mkdir(exist_ok=True)
        if annotations:
            annotations_dir.mkdir(exist_ok=True)
        if sequences:
            sequences_dir.mkdir(exist_ok=True)

        def save_part(name: str, dataset: ProteinDataset):
            if protein_ids:
                dataset.save_protein_ids(protein_ids_dir / f"{name}.txt")
            if annotations:
                if annotation_format == "json":
                    dataset.save(annotations_dir / f"{name}.json")
                elif annotation_format == "cafa5":
                    write_cafa5(dataset, str(annotations_dir / f"{name}.tsv"))
                elif annotation_format == "pdbch":
                    write_pdbch(dataset, str(annotations_dir / f"{name}.tsv"))
                else:
                    raise ValueError(f"Unsupported annotation format: {annotation_format}")
            if sequences:
                dataset.save_sequences_as_fasta(sequences_dir / f"{name}.fasta")

        if self.train_dataset:
            save_part("train", self.train_dataset)
        if self.val_dataset:
            save_part("val", self.val_dataset)
        for name, dataset in self.test_datasets.items():
            if isinstance(dataset, dict):
                # Handle nested dictionaries (like nk/lk with aspects)
                for aspect, aspect_dataset in dataset.items():
                    if aspect_dataset:
                        save_part(f"{name}_{aspect}", aspect_dataset)
            elif dataset:
                # Handle regular ProteinDataset objects
                save_part(name, dataset)
     

class RandomSplit(BaseSplit):
    def __init__(self, dataset_path: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.RANDOM, dataset_path, output_path, test_ratio, val_ratio, seed)


    def split(self):
        raise NotImplementedError("Random split is not implemented yet.")
    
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
    After calling ``split()`` the following attributes are populated

    * ``train_dataset``: training proteins (old release, no new terms)
    * ``val_dataset``: validation slice of the above
    * ``test_datasets``: dictionary of test datasets. 
    * ``test_datasets['nk_lk']``: union of NK + LK
    * ``test_datasets['nk']``: NK datasets, keyed by the aspect. e.g. ``test_datasets['nk']['MFO']``
    * ``test_datasets['lk']``: LK datasets, keyed by the aspect. e.g. ``test_datasets['lk']['MFO']``

    """

    EXP_CODES: ClassVar[set[str]] = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}          # EXP-class evidences
    ASPECTS: ClassVar[tuple[str, ...]] = ("MFO", "BPO", "CCO")
    
    def __init__(self, dataset_path: str, dataset_path_2: str, output_path: Optional[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):

        super().__init__(SplitType.TEMPORAL, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.dataset_2 = ProteinDataset()
        self.dataset_2.load(Path(dataset_path_2)) # new release
        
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
                if ann.evidence_code in self.EXP_CODES:
                    per_aspect[ann.aspect].add(ann.term_id)
            out[uid] = per_aspect
        return out

    def split(self):
        """
        Populate `self.train_dataset`, `self.val_dataset`, `self.test_dataset`, `self.test_nk`, `self.test_lk`.
        Raises
        ------
        ValueError  If the two releases refer to different organisms or have
                    incompatible schemas.
        """

        test_nk_lk = ProteinDataset()         # NK and LK united
        test_nk: dict[str, ProteinDataset] = {a: ProteinDataset() for a in self.ASPECTS}
        test_lk: dict[str, ProteinDataset] = {a: ProteinDataset() for a in self.ASPECTS}


        prev_ids = set(self.dataset.get_protein_ids())
        new_ids  = set(self.dataset_2.get_protein_ids())

        # EXP annotations at t0 and t1
        exp_prev = self._exp_terms_by_aspect(self.dataset.records)
        exp_new  = self._exp_terms_by_aspect(self.dataset_2.records)

        NK_ids: set[str] = set()      # across all ontologies
        LK_ids: set[str] = set()

        # per-ontology classification
        for aspect in self.ASPECTS:
            nk_ds = test_nk[aspect]
            lk_ds = test_lk[aspect]

            # 1. brand-new proteins (absent at t0)
            for uid in new_ids - prev_ids:
                # keep only if the new release has ≥1 EXP annotation **in this aspect**
                if not exp_new[uid][aspect]:
                    continue                     # nothing new for this ontology → skip

                rec = self.dataset_2.records[uid]
                nk_ds.add_record(copy.deepcopy(rec))
                NK_ids.add(uid)

            # 2. proteins present at t0
            for uid in new_ids & prev_ids:
                had_exp_here  = bool(exp_prev[uid][aspect])          # EXP in this ontology at t0?
                had_exp_other = any(exp_prev[uid][a]                 # EXP in other ontology(ies)?
                                    for a in self.ASPECTS if a != aspect)

                gained_new = bool(exp_new[uid][aspect] -             # new EXP term(s) in this ontology
                                   exp_prev[uid][aspect])

                if not gained_new:
                    continue  # nothing new → not part of the test sets

                if not had_exp_here and not had_exp_other:
                    # no EXP anywhere at t0  → NK for *all* aspects
                    rec = copy.deepcopy(self.dataset_2.records[uid])
                    nk_ds.add_record(rec)
                    NK_ids.add(uid)

                elif not had_exp_here and had_exp_other:
                    # matches CAFA Limited-Knowledge definition
                    rec_full = self.dataset_2.records[uid]
                    # keep only the *new* EXP terms for this aspect
                    rec_trim = copy.deepcopy(rec_full)
                    rec_trim.go_annotations = [
                        ann for ann in rec_full.go_annotations
                        if ann.aspect == aspect and
                           ann.evidence_code in self.EXP_CODES and
                           ann.term_id in (exp_new[uid][aspect] - exp_prev[uid][aspect])
                    ]
                    lk_ds.add_record(rec_trim)
                    LK_ids.add(uid)

        # Merge NK & LK subsets across ontologies into global test_dataset
        # Duplicates are ignored
        for aspect in self.ASPECTS:
            for rec in test_nk[aspect].records.values():
                if rec.uid not in test_nk_lk.records:
                    test_nk_lk.add_record(copy.deepcopy(rec))

            for rec in test_lk[aspect].records.values():
                if rec.uid not in test_nk_lk.records:
                    test_nk_lk.add_record(copy.deepcopy(rec))

        #  Train/Val construction (old-release proteins minus all test IDs)
        test_ids = NK_ids | LK_ids
        self.train_dataset = self.dataset.filter_by_protein_ids(
            list(prev_ids - test_ids), inplace=False
        )

        if len(self.train_dataset.records) > 1 and self.val_ratio > 0:
            tr_ids, val_ids = train_test_split(
            self.train_dataset.get_protein_ids(),
            test_size=self.val_ratio, random_state=self.seed
            )
            
            self.val_dataset   = self.train_dataset.filter_by_protein_ids(val_ids, inplace=False)
            self.train_dataset = self.train_dataset.filter_by_protein_ids(tr_ids, inplace=False)

        else:
            self.val_dataset = ProteinDataset()
        
        self.test_datasets = {
            "nk_lk": test_nk_lk,
            "nk": test_nk,
            "lk": test_lk
        }

        logger.info(
            f"[TemporalSplit]\ntrain:{len(self.train_dataset.records)}\n"
            f"val:{len(self.val_dataset.records)}\n"
            f"test_NKLK:{len(self.test_datasets['nk_lk'].records)}\n"
            f"test_nk_MFO:{len(self.test_datasets['nk']['MFO'].records)} \n"
            f"test_nk_BPO:{len(self.test_datasets['nk']['BPO'].records)} \n"
            f"test_nk_CCO:{len(self.test_datasets['nk']['CCO'].records)} \n"
            f"test_lk_MFO:{len(self.test_datasets['lk']['MFO'].records)} \n"
            f"test_lk_BPO:{len(self.test_datasets['lk']['BPO'].records)} \n"
            f"test_lk_CCO:{len(self.test_datasets['lk']['CCO'].records)}"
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
    Split the dataset based on sequence similarity.
    Takes a dataset and splits it based on the sequence similarity of the proteins.
    The split is based on the sequence similarity of the proteins.
    The sequence similarity is based on the sequence similarity of the proteins.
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
        pdb2cluster, cluster2pdb = cdhit_wrapper(ids, [sequences[i] for i in ids], threshold=max_thresh, n_jobs=8)


        # split train and test
        clusters = list(cluster2pdb.values())
        clusters = [c for c in clusters if len(c) > 1] # Filter out clusters with only one member to avoid splitting errors
        if len(clusters) < 3: # Ensure enough clusters exist for train/val/test split
            raise ValueError("Not enough clusters to perform a train/val/test split. Try with more data or adjust CD-HIT threshold.")

        train_clusters, valtest_clusters = train_test_split(clusters, test_size=self.test_ratio + self.val_ratio, random_state=self.seed)
        val_clusters, test_clusters = train_test_split(valtest_clusters, test_size=self.test_ratio / (self.test_ratio + self.val_ratio), random_state=self.seed)

        cluster_split = {}
        for c in train_clusters:
            for id_ in c:
                cluster_split[id_] = 'train'
        for c in val_clusters:
            for id_ in c:
                cluster_split[id_] = 'val'
        for c in test_clusters:
            for id_ in c:
                cluster_split[id_] = 'test'

        train_ids = [id_ for id_, split in cluster_split.items() if split == 'train']
        val_ids = [id_ for id_, split in cluster_split.items() if split == 'val']
        base_test_ids = [id_ for id_, split in cluster_split.items() if split == 'test']

        self.train_dataset = self.dataset.filter_by_protein_ids(train_ids, inplace=False)
        self.val_dataset = self.dataset.filter_by_protein_ids(val_ids, inplace=False)

        self.test_datasets = {}
        for t in sorted(self.thresholds):
            logger.info(f"Filtering test proteins with sequence similarity < {t} to train proteins")
            test_subset = self.dataset.filter_by_protein_ids(base_test_ids, inplace=False)
            filtered_ids = filter_by_similarity(self.train_dataset.get_sequences(), test_subset.get_sequences(), threshold=t, n_jobs=8)
            self.test_datasets[f"test_<{t}"] = self.dataset.filter_by_protein_ids(filtered_ids, inplace=False)

        self.save()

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
