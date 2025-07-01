import logging
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import os
import tempfile
import shutil
import subprocess
from collections import defaultdict
import sys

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

def sequence_identity(seq1, seq2):
    """Simple percent identity: identical chars / length of shorter."""
    matches = sum(a == b for a, b in zip(seq1, seq2))
    return matches / min(len(seq1), len(seq2))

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

def create_random_split(dataset_path: Path, output_path: Path,test_ratio = 0.1, val_ratio = 0.1,seed = 42):
    """Create random train/val/test splits."""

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
    logger(f"Random split saved to {output_file}")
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

def create_species_split(
    species1: str,
    species2: str,
    dataset_path: Path,
    output_path: Path,
    test_ratio: float = 0.1,
    val_ratio: float = 0.1,
    seed: int = 42
):
    """Create splits based on species/taxonomy.
    Args:
        species1 (str): First species ID or "ALL".
        species2 (str): Second species ID or "ALL".
        dataset_path (Path): Path to the input dataset CSV.
        output_path (Path): Path to save the split CSV.
        test_ratio (float): Fraction for test set.
        val_ratio (float): Fraction for validation set.
        seed (int): Random seed for reproducibility.
    """
    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError("The input dataset is empty.")

    if (species1 == "ALL" and species2 == "ALL") or (species1 == species2):
        create_random_split(
            dataset_path=dataset_path,
            output_path=output_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed
        )
        logger.info(f"Species split saved under {output_path} (random split used internally)")
        return

    def contains_taxid(taxonomy_str, taxids):
        return any(f"NCBI_TaxID={t}" in taxonomy_str for t in taxids)

    if species1 != "ALL":
        df_first = df[df['TAXONOMY'].apply(lambda x: contains_taxid(x, {species1}))]
    else:
        df_first = df

    if species2 != "ALL":
        df_second = df[df['TAXONOMY'].apply(lambda x: contains_taxid(x, {species2}))]
    else:
        df_second = df[~df['TAXONOMY'].apply(lambda x: contains_taxid(x, {species1}))]

    train_val = df_first
    test = df_second

    train, val = train_test_split(train_val, test_size=val_ratio, random_state=seed)

    df['SPLIT'] = 'None'
    df.loc[train.index, 'SPLIT'] = 'train'
    df.loc[val.index, 'SPLIT'] = 'val'
    df.loc[test.index, 'SPLIT'] = 'test'

    summary_df = df[['PDB-CHAIN', 'SPLIT']]
    # save results
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"species_split_{species1}_{species2}.csv"

    summary_df.to_csv(output_file, index=False)
    logger.info(f"Species split saved to {output_file}")
    split_csv_to_txt(output_file)
    logger.info(f"Train/test/validation sets saved to the repository directory.")

def cdhit_wrapper(ids, sequences, sim_thresh, n_jobs=1):
    """
    Cluster sequences using CD-HIT.

    Parameters:
        ids (list): List of protein PDB-CHAIN IDs.
        sequences (list): List of protein sequences.
        sim_thresh (float): Similarity threshold for clustering.
        n_jobs (int): Number of threads for CD-HIT.

    Returns:
        pdb2cluster (dict): Mapping of protein pdb-chain IDs to cluster IDs.
        cluster2pdb (dict): Mapping of cluster IDs to protein pdb-chain IDs.
    """
    assert 0.4 <= sim_thresh <= 1.0, "Similarity threshold must be in [0.4, 1]."

    if sim_thresh < 0.5:
        word_size = 2
    elif sim_thresh < 0.6:
        word_size = 3
    elif sim_thresh < 0.7:
        word_size = 4
    else:
        word_size = 5

    assert shutil.which('cd-hit') is not None, "CD-HIT is not installed. Install it from https://github.com/weizhongli/cdhit"

    n_jobs = max(1, n_jobs)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = os.path.join(tmpdir, 'in.fasta')
        out_file = os.path.join(tmpdir, 'out.fasta')
        
        # Write input FASTA file
        with open(in_file, 'w') as f:
            for id, seq in zip(ids, sequences):
                f.write(f">{id}\n{seq}\n")

        # Run CD-HIT
        cmd = [
            'cd-hit',
            '-c', str(sim_thresh),
            '-i', in_file,
            '-o', out_file,
            '-n', str(word_size),
            '-T', str(n_jobs),
            '-M', '0'  # Unlimited memory
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        # Parse cluster assignments
        pdb2cluster = {}
        cluster2pdb = defaultdict(list)
        with open(out_file + '.clstr', 'r') as f:
            for line in f:
                if line.startswith('>'):  # New cluster
                    cluster_id = int(line.split()[1])
                else:  # Sequence entry
                    pdb_id = line.split('>')[1].split('.')[0]
                    pdb2cluster[pdb_id] = cluster_id
                    cluster2pdb[cluster_id].append(pdb_id)

        return pdb2cluster, cluster2pdb

def create_sequence_similarity_split(dataset_path: Path, output_path: Path, thresholds : float, test_ratio=0.1, val_ratio=0.1, n_jobs=1):
    """ Create splits based on sequence similarity clusters using CD-HIT.
        Args:
            dataset_path (str): Path to the input CSV file containing PSB and SEQUENCE columns.
            output_path (str): Path to save the split annotations.
            thresholds (list): List of similarity thresholds for clustering.
            test_ratio (float): Fraction of data for testing.
            val_ratio (float): Fraction of data for validation.
            n_jobs (int): Number of threads for CD-HIT.

        Returns:
            None
    """
    df = pd.read_csv(dataset_path)
    ids = df['PDB-CHAIN'].tolist()
    sequences = df['PDB-SEQUENCE'].tolist()

    thresholds = sorted(thresholds)
    max_thresh = max(thresholds)
    
    logger.info(f"Using max threshold {max_thresh} for main clustering")
    pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, sim_thresh=max_thresh, n_jobs=n_jobs)

    clusters = list(cluster2pdb.values())
    train_clusters, valtest_clusters = train_test_split(clusters, test_size=test_ratio + val_ratio, random_state=42)
    val_clusters, test_clusters = train_test_split(valtest_clusters, test_size=test_ratio / (test_ratio + val_ratio), random_state=42)

    # Split assignment
    cluster_split = {}
    for c in train_clusters:
        for id in c:
            cluster_split[id] = 'train'
    for c in val_clusters:
        for id in c:
            cluster_split[id] = 'val'
    for c in test_clusters:
        for id in c:
            cluster_split[id] = 'test'

    df['SPLIT'] = df['PDB-CHAIN'].map(cluster_split).fillna('none')

    # Calculate max similarity to train proteins for each test protein
    test_ids = df[df['SPLIT'] == 'test']['PDB-CHAIN'].tolist()
    train_seqs = df[df['SPLIT'] == 'train']['PDB-SEQUENCE'].tolist()

    test_similarities = {}

    for test_id in test_ids:
        test_seq = df.loc[df['PDB-CHAIN'] == test_id, 'PDB-SEQUENCE'].values[0]
        max_sim = 0.0
        for train_seq in train_seqs:
            sim = sequence_identity(test_seq, train_seq)
            max_sim = max(max_sim, sim)
        test_similarities[test_id] = max_sim

    # Create subset columns
    for t in thresholds:
        col = f"SUBSET_{t}"
        df[col] = False

    for test_id, max_sim in test_similarities.items():
        for t in thresholds:
            if max_sim < t:
                df.loc[df['PDB-CHAIN'] == test_id, f"SUBSET_{t}"] = True

    # Save results
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"sequence_split_{'_'.join(str(t) for t in thresholds)}.csv"

    df.to_csv(output_file, index=False)
    logger.info(f"Sequence split result saved to {output_file}")

    split_csv_to_txt(output_file)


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


