from profuse.data.io.loader_registry import register_loader
from profuse.data.io.cafa import load_cafa3, load_cafa5, load_cafa6, load_cafa, load_cafa_auto, load_cafa_files
from profuse.data.io.pdbch import load_pdbch
from profuse.data.io.blastknn import load_blastknn
from profuse.data.dataset import ProteinDataset

@register_loader("cafa3")
def _load_cafa3(path: str) -> ProteinDataset:
    return load_cafa3(path)

@register_loader("cafa5")
def _load_cafa5(path: str) -> ProteinDataset:
    return load_cafa5(path)

@register_loader("cafa6")
def _load_cafa6(path: str) -> ProteinDataset:
    return load_cafa6(path)

@register_loader("cafa_auto")
def _load_cafa_auto(path: str) -> ProteinDataset:
    return load_cafa_auto(path)

@register_loader("cafa")
def _load_cafa(path: str) -> ProteinDataset:
    return load_cafa(path)

@register_loader("pdbch")
def _load_pdbch(path: str) -> ProteinDataset:
    return load_pdbch(path)

@register_loader("blastknn")
def _load_blastknn(path: str) -> ProteinDataset:
    return load_blastknn(path, split="both")

@register_loader("blastknn_training")
def _load_blastknn_training(path: str) -> ProteinDataset:
    return load_blastknn(path, split="train")

@register_loader("blastknn_validation")
def _load_blastknn_validation(path: str) -> ProteinDataset:
    return load_blastknn(path, split="val")

def _load_cafa5_split_dataset(path: str, name: str, additional_metadata: dict = None) -> ProteinDataset:
    """Helper function to load datasets with CAFA5-style train/val/test splits.
    
    Args:
        path: Path to dataset directory
        name: Dataset name for metadata
        additional_metadata: Optional dict of additional metadata fields
    
    Returns:
        ProteinDataset with merged records and split information
    """
    from pathlib import Path
    
    path = Path(path)
    
    # Load all splits
    train_dataset = load_cafa_files(
        fasta_file=path / "train_sequences.fasta",
        go_term_file=path / "train_annotations.tsv",
        version="5",
        split="train"
    )
    
    val_dataset = load_cafa_files(
        fasta_file=path / "val_sequences.fasta",
        go_term_file=path / "val_annotations.tsv",
        version="5",
        split="val"
    )
    
    test_dataset = load_cafa_files(
        fasta_file=path / "test_sequences.fasta",
        go_term_file=path / "test_annotations.tsv",
        version="5",
        split="test"
    )
    
    # Merge with ProteinDataset.__add__ rather than a dict update: a protein listed in
    # several splits (CAFA limited-knowledge proteins are in both val and test) keeps one
    # record per split instead of the later split overwriting the earlier one.
    dataset = train_dataset + val_dataset + test_dataset
    dataset.metadata["name"] = name
    dataset.metadata["type"] = "sequence"
    
    # Add any additional metadata
    if additional_metadata:
        dataset.metadata.update(additional_metadata)
    
    # Set up splits in metadata
    dataset.metadata["splits"] = {
        "train": set(train_dataset.records.keys()),
        "val": set(val_dataset.records.keys()),
        "test": set(test_dataset.records.keys())
    }
    
    return dataset


@register_loader("blast_knn")
def _load_blast_knn(path: str) -> ProteinDataset:
    """Load profuse-blastknn dataset with flat file structure."""
    return _load_cafa5_split_dataset(path, name="profuse-blastknn")


@register_loader("profuse-cafa5")
def _load_profuse_cafa5(path: str) -> ProteinDataset:
    """Load profuse-cafa5 dataset with flat file structure."""
    return _load_cafa5_split_dataset(
        path, 
        name="profuse-cafa5",
        additional_metadata={"cafa_version": "5"}
    )


@register_loader("profuse-cafa5-unfiltered")
def _load_profuse_cafa5_unfiltered(path: str) -> ProteinDataset:
    """Load profuse-cafa5-unfiltered dataset with flat file structure."""
    return _load_cafa5_split_dataset(
        path,
        name="profuse-cafa5-unfiltered",
        additional_metadata={"cafa_version": "5"}
    )