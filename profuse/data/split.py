import logging
from pathlib import Path
import pandas as pd
import pandas as pd
from enum import Enum
from abc import ABC, abstractmethod
from typing import List, Literal
from sklearn.model_selection import train_test_split
from profuse.schema.core import ProteinDataset, ProteinRecord
from profuse.io.cafa5 import write_cafa5
from profuse.io.pdbch import write_pdbch
from profuse.data.sequence_utils import cdhit_wrapper, filter_by_similarity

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
    def __init__(self, split_type: SplitType, dataset_path: Path, output_path: Path = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        self.split_type = split_type
        self.dataset_path = Path(dataset_path)
        self.output_path = Path(output_path) if output_path else dataset_path.parent / f"{split_type.value}_split"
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
                self.train_dataset.save(self.output_path / "train.json")
                self.test_dataset.save(self.output_path / "test.json")
                self.val_dataset.save(self.output_path / "val.json")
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
    Split the dataset based on temporal order.
    Takes two datasets and splits them based on the temporal order of the datasets.
    The first dataset is the previous release of the dataset.
    The second dataset is the new release of the dataset.
    The split is based on the temporal order of the datasets.
    newly annotated proteins are in the test set.
    """
    def __init__(self, dataset_path: Path, dataset_path_2: Path, output_path: Path = None, test_ratio: float = 0.1, val_ratio: float = 0.1, seed: int = 42):
        super().__init__(SplitType.TEMPORAL, dataset_path, output_path, test_ratio, val_ratio, seed)
        self.dataset_2 = ProteinDataset()
        self.dataset_2.load(dataset_path_2)

    def split(self):
        raise NotImplementedError("Temporal split is not implemented yet.")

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
        if self.test_species is not None and not isinstance(self.test_species, (str, list)):
            raise ValueError(f"Test species must be a string or a list of strings. Got {type(self.test_species)}")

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
        print(f"[DEBUG] cluster2pdb type: {type(cluster2pdb)}")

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

    def save(self, protein_ids: bool = True, annotations: bool = False, annotation_format: Literal["json", "cafa5", "pdbch"] = "json", sequences: bool = False):
        if protein_ids:
            self.train_dataset.save_protein_ids(self.output_path / "train.txt")
            self.val_dataset.save_protein_ids(self.output_path / "val.txt")
            for name, ds in self.test_datasets.items():
                ds.save_protein_ids(self.output_path / f"{name}.txt")

        if annotations:
            if annotation_format == "json":
                self.train_dataset.save(self.output_path / "train.json")
                self.val_dataset.save(self.output_path / "val.json")
                for name, ds in self.test_datasets.items():
                    ds.save(self.output_path / f"{name}.json")
            elif annotation_format == "cafa5":
                write_cafa5(self.train_dataset, self.output_path / "train.cafa5")
                write_cafa5(self.val_dataset, self.output_path / "val.cafa5")
                for name, ds in self.test_datasets.items():
                    write_cafa5(ds, self.output_path / f"{name}.cafa5")
            elif annotation_format == "pdbch":
                write_pdbch(self.train_dataset, self.output_path / "train.pdbch")
                write_pdbch(self.val_dataset, self.output_path / "val.pdbch")
                for name, ds in self.test_datasets.items():
                    write_pdbch(ds, self.output_path / f"{name}.pdbch")
            else:
                raise ValueError(f"Unsupported annotation format: {annotation_format}")

        if sequences:
            self.train_dataset.save_sequences_as_fasta(self.output_path / "train.fasta")
            self.val_dataset.save_sequences_as_fasta(self.output_path / "val.fasta")
            for name, ds in self.test_datasets.items():
                ds.save_sequences_as_fasta(self.output_path / f"{name}.fasta")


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
