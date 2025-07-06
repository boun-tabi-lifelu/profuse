import logging
from pathlib import Path
import pandas as pd
import pandas as pd
from typing import Optional
from enum import Enum
from abc import ABC, abstractmethod
from typing import List, Literal, Set
from sklearn.model_selection import train_test_split
from profuse.schema.core import ProteinDataset, ProteinRecord
from profuse.io.cafa5 import write_cafa5
from profuse.io.pdbch import write_pdbch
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
    def __init__(self, split_type: SplitType, dataset_path: Path, output_path: Optional[Path] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        self.split_type = split_type
        self.dataset_path = dataset_path
        self.output_path = output_path if output_path else dataset_path.parent / f"{split_type.value}_split"
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.test_ratio = test_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.dataset = ProteinDataset()
        self.dataset.load(dataset_path)
        self.train_dataset = None
        self.test_dataset = None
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
        """"
        Save the split to a file. PRoteins ? anotations? sequences? 
        Args:
            protein_ids (bool): Whether to save the protein IDs.
            annotations (bool): Whether to save the annotations.
            sequences (bool): Whether to save the sequences.
        """
        # TODO: decide on the annotation save format. json, cafa5, pdbch, etc. 
        if protein_ids:
            self.train_dataset.save_protein_ids(self.output_path / "train.txt")
            self.test_dataset.save_protein_ids(self.output_path / "test.txt")
            self.val_dataset.save_protein_ids(self.output_path / "val.txt")

        if annotations:
            if annotation_format == "json":
                self.train_dataset.save_annotations(self.output_path / "train.json")
                self.test_dataset.save_annotations(self.output_path / "test.json")
                self.val_dataset.save_annotations(self.output_path / "val.json")
            elif annotation_format == "cafa5":
                # TODO: decide if this is needed. 
                write_cafa5(self.train_dataset, self.output_path / "train.cafa5")
                write_cafa5(self.test_dataset, self.output_path / "test.cafa5")
                write_cafa5(self.val_dataset, self.output_path / "val.cafa5")
            elif annotation_format == "pdbch":
                # TODO: decide if this is needed. 
                write_pdbch(self.train_dataset, self.output_path / "train.pdbch")
                write_pdbch(self.test_dataset, self.output_path / "test.pdbch")
                write_pdbch(self.val_dataset, self.output_path / "val.pdbch")
            else:
                raise ValueError(f"Unsupported annotation format: {annotation_format}")     
            
        if sequences:
            self.train_dataset.save_sequences_as_fasta(self.output_path / "train.fasta")
            self.test_dataset.save_sequences_as_fasta(self.output_path / "test.fasta")
            self.val_dataset.save_sequences_as_fasta(self.output_path / "val.fasta")
     

class RandomSplit(BaseSplit):
    def __init__(self, dataset_path: Path, output_path: Path = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.RANDOM, dataset_path, output_path, test_ratio, val_ratio, seed)


    def split(self):
        raise NotImplementedError("Random split is not implemented yet.")
    
class TemporalSplit(BaseSplit):
    """
    TemporalSplit performs a time-aware data split using two dataset releases.

    The first dataset (`dataset_path`) represents the previous release,
    and the second (`dataset_path_2`) is the more recent release.

    The splitting strategy is as follows:
    - Proteins that are entirely new in the recent release (i.e., not in the old release) are added to the test set.
    - Proteins that gained new GO terms in the new release are also added to the test set (only the new terms are retained).
    - All remaining proteins from the old release are used for training and validation.

    This allows evaluation on genuinely novel annotations, simulating real-world model deployment.
    """
    def __init__(self, dataset_path: Path, dataset_path_2: Path, output_path: Optional[Path] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.TEMPORAL, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.dataset_2 = ProteinDataset()
        self.dataset_2.load(dataset_path_2) # new release

    def split(self):
        """
        Populate `self.train_dataset`, `self.val_dataset`, `self.test_dataset`.
        Raises
        ------
        ValueError  If the two releases refer to different organisms or have
                    incompatible schemas.
        """
        prev_ids: Set[str] = set(self.dataset.get_protein_ids())
        new_ids:  Set[str] = set(self.dataset_2.get_protein_ids())

        brand_new_ids = new_ids - prev_ids # proteins that are new in the new release

        incremental_ids: set[str] = set()
        ann_prev = self.dataset.get_annotations()      # {uid: [GO terms]}
        ann_new  = self.dataset_2.get_annotations()

        for pid in new_ids & prev_ids:
            old_terms = set(ann_prev.get(pid, []))
            cur_terms = set(ann_new.get(pid, []))
            if cur_terms - old_terms:          # ≥1 novel GO term
                incremental_ids.add(pid)

        test_ids = brand_new_ids | incremental_ids
        
        # Training dataset = everything from the *old* release EXCEPT test_ids
        self.train_dataset = self.dataset.filter_by_protein_ids(
            list(prev_ids - test_ids), inplace=False
        )

        # Validation dataset = random slice of training
        tr_ids, val_ids = train_test_split(
            self.train_dataset.get_protein_ids(),
            test_size=self.val_ratio,
            random_state=self.seed,
        )
        self.val_dataset   = self.train_dataset.filter_by_protein_ids(val_ids, inplace=False)
        self.train_dataset = self.train_dataset.filter_by_protein_ids(tr_ids, inplace=False)

        # Test dataset = everything from the *new* release EXCEPT test_ids
        
        self.test_dataset = ProteinDataset()
        
        for record in self.dataset_2.filter_by_protein_ids(list(brand_new_ids), inplace=False).records.values():
            self.test_dataset.add_record(record)        

        
        for pid in incremental_ids:
            rec_old = self.dataset.records[pid]      # from old release
            rec_new = self.dataset_2.records[pid]    # from new release

            new_only_terms = set(rec_new.get_go_terms()) - set(rec_old.get_go_terms())
            if not new_only_terms:                      # safety net
                continue

            # clone & shrink
            test_rec = copy.deepcopy(rec_new)
            test_rec.go_annotations = [
                    ann for ann in rec_new.go_annotations if ann.term_id in new_only_terms
                ]

            self.test_dataset.add_record(test_rec)
        
        logger.info(
            f"Temporal split ready – train:{len(self.train_dataset.records)} "
            f"val:{len(self.val_dataset.records)} test:{len(self.test_dataset.records)}"
        )


class SpeciesSplit(BaseSplit):
    """
    Split the dataset based on species. 
    Takes a dataset and splits it based on the species of the proteins.
    The split is based on the species of the proteins.
    The species is based on the taxon_id of the proteins.
    Should support train/test same species. 
    Should support train/test different species.
    Should support train/test different species.
    Should support train/test different species.
    Should support train/test different species.
    """
    def __init__(self, species: str, dataset_path: Path, output_path: Path = None, test_species: List[str] = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.SPECIES, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.species = species
        self.test_species = test_species

    def split(self):
        if not self.test_species:
            self.dataset.filter_by_species(self.species)
            split = RandomSplit(self.dataset, self.output_path, self.test_ratio, self.val_ratio, self.seed)
            split.split()
            split.save()
        else:
            self.train_dataset = self.dataset.filter_by_species(self.species, inplace=False)
            if type(self.test_species) == str:
                self.test_dataset = self.dataset.filter_by_species(self.test_species, inplace=False)
            elif type(self.test_species) == list:
                for species in self.test_species:
                    self.test_dataset = self.dataset.filter_by_species(species, inplace=False)
                    split = RandomSplit(self.train_dataset, self.output_path, self.test_ratio, self.val_ratio, self.seed)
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
    def __init__(self, thresholds: List[float], dataset_path: Path, output_path: Path = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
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
    def __init__(self, thresholds: List[float], dataset_path: Path, output_path: Path = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.STRUCTURAL_SIMILARITY, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.thresholds = thresholds
    def split(self):
        raise NotImplementedError("Structural similarity split is not implemented yet.")
