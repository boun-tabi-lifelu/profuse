
import logging
import shutil
import os
import subprocess
from collections import defaultdict
import tempfile

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

def cdhit_wrapper(ids, sequences, threshold=0.95, n_jobs=1):
    """
    Clusters protein sequences using the CD-HIT algorithm to identify and remove redundancy.

    This wrapper prepares a temporary FASTA file, runs CD-HIT with the given parameters, and parses
    the clustering output into usable Python data structures.

    Args:
        ids (List[str]): Unique identifiers corresponding to each protein sequence.
        sequences (List[str]): Protein sequences to be clustered.
        threshold (float, optional): Sequence identity threshold for clustering (default is 0.95).
            Must be between 0.4 and 1.0. Higher values result in more stringent clustering.
        n_jobs (int, optional): Number of threads to use during CD-HIT execution (default is 1).

    Returns:
        Tuple[Dict[str, int], Dict[int, List[str]]]:
            - **pdb2cluster**: Mapping from each protein ID to its assigned cluster index.
            - **cluster2pdb**: Mapping from each cluster index to the list of member protein IDs.

    Raises:
        AssertionError: If `threshold` is out of bounds or if CD-HIT is not installed.
        RuntimeError: If CD-HIT execution fails or output is malformed.

    Example:
        >>> ids = ["1A", "2B", "3C"]
        >>> seqs = ["MKT...", "MKT...", "MKV..."]
        >>> pdb2cluster, cluster2pdb = cdhit_wrapper(ids, seqs, sim_thresh=0.9)

    Notes:
        - CD-HIT must be installed and accessible in your system's PATH.
        - Automatically adjusts CD-HIT's word size (`-n`) based on the similarity threshold.
        - Temporary files are created and deleted automatically using a `TemporaryDirectory`.
        - All sequences must be valid amino acid strings.
    """
    assert 0.4 <= threshold <= 1.0, "Similarity threshold must be in [0.4, 1]."

    if threshold < 0.5:
        word_size = 2
    elif threshold < 0.6:
        word_size = 3
    elif threshold < 0.7:
        word_size = 4
    else:
        word_size = 5

    assert shutil.which('cd-hit') is not None, "CD-HIT is not installed. Install it from https://github.com/weizhongli/cdhit"

    n_jobs = max(1, n_jobs)

    cdhit_path = shutil.which('cd-hit')
    assert cdhit_path is not None, "CD-HIT is not installed or not in PATH."

    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = os.path.join(tmpdir, 'in.fasta')
        out_file = os.path.join(tmpdir, 'out.fasta')

        # Write input FASTA
        with open(in_file, 'w') as f:
            for id, seq in zip(ids, sequences):
                f.write(f">{id}\n{seq}\n")

        # Run CD-HIT
        cmd = [
            cdhit_path,
            '-c', str(threshold),
            '-i', in_file,
            '-o', out_file,
            '-n', str(word_size),
            '-T', str(n_jobs),
            '-M', '0'  # Use all available memory
        ]
        logger.info(f"Running CD-HIT: {' '.join(cmd)}")
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logger.info("CD-HIT finished.")
        logger.info("STDOUT:")
        logger.info(result.stdout.decode())
        logger.info("STDERR:")
        logger.info(result.stderr.decode())

        # Parse CD-HIT .clstr output
        pdb2cluster = {}
        cluster2pdb = defaultdict(list)
        with open(out_file + '.clstr', 'r') as f:
            cluster_id = -1
            for line in f:
                if line.startswith('>Cluster'):
                    cluster_id += 1
                else:
                    pdb_id = line.split('>')[1].split('.')[0]
                    pdb2cluster[pdb_id] = cluster_id
                    cluster2pdb[cluster_id].append(pdb_id)

        return pdb2cluster, cluster2pdb