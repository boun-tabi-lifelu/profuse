import logging
from pathlib import Path
import pandas as pd
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

def split_csv_to_txt(csv_path:Path) -> Path:
    # read the CSV file 
    df = pd.read_csv(csv_path)
    
    # Define output filenames for the splits
    file_mapping = {
        'train': 'train.txt',
        'val': 'valid.txt',
        'test': 'test.txt'
    }
    
    # Write to files using 'with' to ensure they are closed properly
    for split_type, filename in file_mapping.items():
        with open(filename, 'w') as f:
            ids = df.loc[df['SPLIT'] == split_type, 'PDB-CHAIN']
            f.write('\n'.join(map(str, ids)) + '\n')


def create_split(split_type: str, dataset_path: str, output_path: str):
    """
    Create dataset splits based on specified criteria.
    
    Args:
        split_type: Type of split to create (random, temporal, species, etc.)
        dataset_path: Path to input dataset
        output_path: Path to save the splits
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    logger.info(f"Creating {split_type} split...")
    
    if split_type == "random":
        create_random_split(dataset_path, output_path)
    elif split_type == "temporal":
        create_temporal_split(dataset_path, output_path)
    elif split_type == "species":
        create_species_split(dataset_path, output_path)
    elif split_type == "sequence_similarity":
        create_sequence_similarity_split(dataset_path, output_path)
    elif split_type == "structural_similarity":
        create_structural_similarity_split(dataset_path, output_path)
    else:
        raise ValueError(f"Unknown split type: {split_type}")

def create_random_split(dataset_path: Path, output_path: Path):
    """Create random train/val/test splits."""
    test_ratio = 0.1
    val_ratio = 0.1
    seed = 42
    logger.info("Performing random dataset split...")
    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError("The input CSV file is empty.")

    indices = df.index
    train_indices, valtest_indices = train_test_split(indices, test_size=test_ratio + val_ratio, random_state=seed)
    val_indices, test_indices = train_test_split(valtest_indices, test_size=test_ratio / (test_ratio + val_ratio), random_state=seed)

    # split labels
    df['SPLIT'] = 'None'  
    df.loc[train_indices, 'SPLIT'] = 'train'
    df.loc[val_indices, 'SPLIT'] = 'val'
    df.loc[test_indices, 'SPLIT'] = 'test'

    # save results
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / "random_split.csv"
    df[['PDB-CHAIN', 'SPLIT']].to_csv(output_file, index=False)
    print(f"Random split saved to {output_file}")
    split_csv_to_txt(output_file)

def create_temporal_split(first_dataset_path: Path, second_dataset_path: Path, output_path: Path):
    """Create temporal splits based on dates."""
    """
    Perform a temporal split of GO annotations between two releases of protein data.

    Args:
        first_dataset_path (str): Path to the CSV file for the previous release.
        second_dataset_path (str): Path to the CSV file for the new release.
        output_path (str, optional): Path to save the resulting split CSV. Default is None.

    Returns:
        tuple: (output_csv, len_prev, len_new)
            - output_path (str or None): Path to the saved CSV file, if specified.
    """
    previous_release_ids = get_uniprot_id(first_dataset_path)
    new_release_ids = get_uniprot_id(second_dataset_path)

    len_prev = len(previous_release_ids)
    len_new = len(new_release_ids)

    previous_set = set(previous_release_ids)
    new_set = set(new_release_ids)

    # Identify overlapping IDs and new annotations for training and testing
    common_ids = previous_set.intersection(new_set)

    # Create mappings of GO annotations to their respective IDs
    previous_data = pd.read_csv(first_dataset_path).set_index("ID")
    new_data = pd.read_csv(second_dataset_path).set_index("ID")

    train_data = []
    test_data = []

    for protein_id in common_ids:
        prev_annotations = previous_data.loc[protein_id, "GO ANNOTATIONS"] if protein_id in previous_data.index else ""
        new_annotations = new_data.loc[protein_id, "GO ANNOTATIONS"] if protein_id in new_data.index else ""

        prev_annotations = set(prev_annotations.split(",")) if pd.notna(prev_annotations) else set()
        new_annotations = set(new_annotations.split(",")) if pd.notna(new_annotations) else set()

        # Train set contains previous annotations
        train_annotations = prev_annotations
        # Test set contains new annotations not in the train set
        test_annotations = new_annotations - prev_annotations

        for term in train_annotations:
            train_data.append((protein_id, term, "train"))

        for term in test_annotations:
            test_data.append((protein_id, term, "test"))

    # Combine train and test data
    combined_data = train_data + test_data

    # Convert to DataFrame
    splitted_df = pd.DataFrame(combined_data, columns=["ID", "GO_term", "split_type"])

    # Save the DataFrame to a CSV file if an output path is provided
    if output_path:
        splitted_df.to_csv(output_path, index=False)

    return output_path
def get_uniprot_id(input_csv):
    """
    Extract UniProt IDs from a CSV file.

    Args:
        input_csv (str): Path to the input CSV file containing an 'ID' column.

    Returns:
        list: List of IDs extracted from the input CSV file.
    """
    input_df = pd.read_csv(input_csv)
    input_ids = input_df["ID"].tolist()
    return input_ids

def create_species_split(dataset_path: Path, output_path: Path):
    """Create splits based on species/taxonomy."""
    # TODO: Implement species-based splitting

def create_sequence_similarity_split(dataset_path: Path, output_path: Path):
    """Create splits based on sequence similarity clusters."""
    # TODO: Implement sequence similarity-based splitting

def check_foldseek_version():
    """Check Foldseek version compatibility."""
    import subprocess
    try:
        version = subprocess.check_output(['foldseek', 'version'], 
                                       stderr=subprocess.STDOUT).decode()
        # Add version compatibility check if needed
        return True
    except:
        return False

def create_structural_similarity_split(dataset_path: Path, output_path: Path):
    """Create splits based on structural similarity."""
    if not check_foldseek_version():
        raise RuntimeError("Foldseek not found or incompatible version")
    # TODO: Implement structural similarity-based splitting 