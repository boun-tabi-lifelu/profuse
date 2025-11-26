
import logging
import shutil
import os
import subprocess
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

def _cdhit_word_size(threshold: float) -> int:
    """
    CD-HIT word size based on threshold.
    Args:
        threshold (float): Threshold for CD-HIT clustering.
    Returns:
        int: Word size for CD-HIT clustering.
    """
    if threshold >= 0.7:
        return 5
    elif threshold >= 0.6:
        return 4
    elif threshold >= 0.5:
        return 3
    else:
        return 2
    

def cdhit_wrapper(sequences: Dict[str, str], threshold: float = 0.95, n_jobs: int = 1) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """
    CD-HIT wrapper.
    Args:
        sequences (Dict[str, str]): Dictionary of protein ID -> sequence.
        threshold (float): Threshold for CD-HIT clustering.
        n_jobs (int): Number of threads for CD-HIT.
    Returns:
        List[List[str]]: List of clusters, each cluster is a list of protein IDs.

    Example:
        >>> ids = ["P00533", "P00534", "P00535"]
        >>> sequences = {"P00533": "MALWMRLLPLLALLALWGPDPAAA", "P00534": "MALWMRLLPLLALLALWGPDPAAA", "P00535": "MALWMRLLPLLALLALWGPDPAAA"}
        >>> threshold = 0.95
        >>> n_jobs = 1
        >>> cluster2pdb = cdhit_wrapper(ids, sequences, threshold, n_jobs)
        >>> print(cluster2pdb)
    """
    assert 0.4 <= threshold <= 1.0, "Threshold must be in [0.4, 1.0]"
    word_size = _cdhit_word_size(threshold)
    assert shutil.which("cd-hit"), "CD-HIT must be installed and in PATH"

    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = Path(tmpdir) / "input.fasta"
        out_file = Path(tmpdir) / "output.fasta"

        with open(in_file, 'w') as f:
            for id_, seq in sequences.items():
                f.write(f">{id_}\n{seq}\n")

        cmd = [
            "cd-hit", 
            "-i", str(in_file), 
            "-o", str(out_file),
            "-c", str(threshold), 
            "-n", str(word_size),
            "-T", str(n_jobs), # Number of threads
            "-M", "0" # 0 means no memory limit
        ]
        subprocess.run(cmd, check=True)

        cluster2pdb = []
        
        with open(str(out_file) + ".clstr", 'r') as f:
            cluster_id = -1
            for line in f:   
                if line.startswith('>Cluster'):
                    if cluster is not None:
                        cluster2pdb.append(cluster)
                    cluster = []
                else:
                    try:
                        pdb_id = line.split('>')[1].split('.')[0]
                    except IndexError:
                        print(f"Error parsing line: {line}")
                    cluster2pdb[cluster_id].append(pdb_id)
        return list(cluster2pdb.values())

def filter_by_similarity(train_seqs: Dict[str, str], test_seqs: Dict[str, str], threshold: float, n_jobs: int = 8) -> List[str]:
    """
    Filter test proteins by keeping only those with no match ≥ threshold to any train protein.
    Args:
        train_seqs (Dict[str, str]): Dictionary of train protein_id -> sequence.
        test_seqs (Dict[str, str]): Dictionary of test protein_id -> sequence.
        threshold (float): Sequence identity threshold (e.g. 0.3).
        n_jobs (int): Number of threads for CD-HIT.
    Returns:
        List[str]: Filtered test protein IDs with no similar match in train_seqs.

    Example:
        >>> train_seqs = {"P00533": "MALWMRLLPLLALLALWGPDPAAA", "P00534": "MALWMRLLPLLALLALWGPDPAAA", "P00535": "MALWMRLLPLLALLALWGPDPAAA"}
        >>> test_seqs = {"P00536": "MALWMRLLPLLALLALWGPDPAAA", "P00537": "MALWMRLLPLLALLALWGPDPAAA", "P00538": "MALWMRLLPLLALLALWGPDPAAA"}
        >>> threshold = 0.3
        >>> n_jobs = 1
        >>> filtered_test_ids = filter_by_similarity(train_seqs, test_seqs, threshold, n_jobs)
        >>> print(filtered_test_ids)
    """

    # Return early if no test sequences are provided; nothing to filter
    if not test_seqs:
        return []
    
    # Return all test sequences if train set is empty — nothing to compare against
    if not train_seqs:
        return list(test_seqs.keys())

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        all_records = []
        for pid, seq in train_seqs.items():
            all_records.append(SeqRecord(seq=seq, id=f"train|{pid}", description=""))
        for pid, seq in test_seqs.items():
            all_records.append(SeqRecord(seq=seq, id=f"test|{pid}", description=""))

        fasta_file = tmpdir / "all.fasta"
        SeqIO.write(all_records, fasta_file, "fasta")

        cmd = [
            "cd-hit", "-i", str(fasta_file), 
            "-o", str(tmpdir / "clustered"),
            "-c", str(threshold), 
            "-n", str(_cdhit_word_size(threshold)),
            "-T", str(n_jobs), 
            "-M", "16000"
        ]
        subprocess.run(cmd, check=True)

        clustered_with_train = set()
        current_cluster = []
        has_train = False

        with open(str(tmpdir / "clustered.clstr")) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">Cluster"):
                    if has_train:
                        for entry in current_cluster:
                            if entry.startswith("test|"):
                                clustered_with_train.add(entry.split("|")[1])
                    current_cluster = []
                    has_train = False
                else:
                    seq_id = line.split('>')[1].split('...')[0]
                    current_cluster.append(seq_id)
                    if seq_id.startswith("train|"):
                        has_train = True

            if has_train:
                for entry in current_cluster:
                    if entry.startswith("test|"):
                        clustered_with_train.add(entry.split("|")[1])

        return [pid for pid in test_seqs if pid not in clustered_with_train]
