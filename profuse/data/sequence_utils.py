import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)


def _cdhit_word_size(threshold: float) -> int:
    if threshold >= 0.7:
        return 5
    elif threshold >= 0.6:
        return 4
    elif threshold >= 0.5:
        return 3
    else:
        return 2


def cdhit_wrapper(
    ids: List[str],
    sequences,
    threshold: float = 0.95,
    n_jobs: int = 1,
) -> Tuple[Dict[str, int], Dict[int, List[str]]]:
    """
    CD-HIT wrapper.
    Returns:
        (pdb2cluster, cluster2pdb)
        pdb2cluster  : Dict[str, int]       protein_id -> cluster_id
        cluster2pdb  : Dict[int, List[str]] cluster_id -> list of protein_ids
    """
    assert 0.3 <= threshold <= 1.0, "Threshold must be in [0.3, 1.0]"
    assert shutil.which("cd-hit"), "CD-HIT must be installed and in PATH"

    ids_list = list(ids)
    seqs_list = list(sequences)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_file  = Path(tmpdir) / "input.fasta"
        out_file = Path(tmpdir) / "output.fasta"

        # Use integer indices as FASTA IDs to avoid CD-HIT truncation issues
        with open(in_file, "w") as f:
            for idx, (id_, seq) in enumerate(zip(ids_list, seqs_list)):
                f.write(f">{idx}\n{seq}\n")

        cmd = [
            "cd-hit", "-i", str(in_file), "-o", str(out_file),
            "-c", str(threshold), "-n", str(_cdhit_word_size(threshold)),
            "-T", str(n_jobs), "-M", "0",
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        idx2cluster:  Dict[int, int]       = {}
        cluster2idxs: Dict[int, List[int]] = defaultdict(list)

        with open(str(out_file) + ".clstr") as f:
            cluster_id = -1
            for line in f:
                if line.startswith(">Cluster"):
                    cluster_id += 1
                else:
                    part = line.split(">", 1)
                    if len(part) < 2:
                        continue
                    raw_id = part[1].split("...")[0].strip()
                    try:
                        idx = int(raw_id)
                    except ValueError:
                        logger.warning("Unexpected non-integer ID in .clstr: %r", raw_id)
                        continue
                    idx2cluster[idx] = cluster_id
                    cluster2idxs[cluster_id].append(idx)

        pdb2cluster: Dict[str, int] = {
            ids_list[idx]: cid for idx, cid in idx2cluster.items()
        }
        cluster2pdb: Dict[int, List[str]] = {
            cid: [ids_list[i] for i in idxs]
            for cid, idxs in cluster2idxs.items()
        }

        return pdb2cluster, cluster2pdb


def _cdhit_2d_wrapper(
    db_ids:    List[str],
    db_seqs:   List[str],
    query_ids: List[str],
    query_seqs: List[str],
    threshold: float,
    n_jobs: int = 8,
) -> List[str]:
    """
    Run cd-hit-2d: compare query sequences against a pre-clustered database.
    Returns the list of query IDs that have NO hit in db at >= threshold.
    (i.e. the proteins that are sufficiently dissimilar from the database)

    cd-hit-2d clusters query seqs against db and writes ONLY the query sequences
    that do NOT cluster with any db sequence into the output FASTA.
    The .clstr file lists the matched query sequences.
    """
    assert shutil.which("cd-hit-2d"), "cd-hit-2d must be installed and in PATH"

    db_ids_list    = list(db_ids)
    db_seqs_list   = list(db_seqs)
    query_ids_list = list(query_ids)
    query_seqs_list = list(query_seqs)

    # Map integer index → original ID for both db and query
    # db indices:    0 .. len(db)-1
    # query indices: 0 .. len(query)-1  (separate file, so indices independent)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file    = Path(tmpdir) / "db.fasta"
        query_file = Path(tmpdir) / "query.fasta"
        out_file   = Path(tmpdir) / "output"

        with open(db_file, "w") as f:
            for idx, seq in enumerate(db_seqs_list):
                f.write(f">{idx}\n{seq}\n")

        with open(query_file, "w") as f:
            for idx, seq in enumerate(query_seqs_list):
                f.write(f">{idx}\n{seq}\n")

        cmd = [
            "cd-hit-2d",
            "-i",  str(db_file),
            "-i2", str(query_file),
            "-o",  str(out_file),
            "-c",  str(threshold),
            "-n",  str(_cdhit_word_size(threshold)),
            "-T",  str(n_jobs),
            "-M",  "0",
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        # The output FASTA contains query sequences that did NOT match the db.
        # Parse the output FASTA to get the surviving query integer indices.
        surviving_indices: List[int] = []
        out_fasta = Path(str(out_file))
        if out_fasta.exists():
            with open(out_fasta) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith(">"):
                        raw_id = line[1:].split()[0]
                        try:
                            surviving_indices.append(int(raw_id))
                        except ValueError:
                            logger.warning("Unexpected non-integer ID in cd-hit-2d output: %r", raw_id)

        return [query_ids_list[i] for i in surviving_indices]


def compute_max_identity_to_train(
    train_seqs: Dict[str, str],
    test_seqs:  Dict[str, str],
    threshold:  float,
    n_jobs:     int = 8,
) -> Dict[str, float]:
    """
    For each test protein, determine if it has a match >= threshold in train.
    Uses cd-hit-2d which is the correct tool for this: it clusters queries
    against a pre-built database and only outputs queries with NO match.

    Returns:
        uid -> threshold  if the protein has a train match
        uid -> 0.0        if the protein has NO train match
    """
    if not test_seqs:
        return {}
    if not train_seqs:
        return {uid: 0.0 for uid in test_seqs}

    train_ids_list  = list(train_seqs.keys())
    train_seqs_list = [train_seqs[uid] for uid in train_ids_list]
    test_ids_list   = list(test_seqs.keys())
    test_seqs_list  = [test_seqs[uid] for uid in test_ids_list]

    # surviving = test proteins with NO match to train at threshold
    surviving = _cdhit_2d_wrapper(
        db_ids=train_ids_list,
        db_seqs=train_seqs_list,
        query_ids=test_ids_list,
        query_seqs=test_seqs_list,
        threshold=threshold,
        n_jobs=n_jobs,
    )

    surviving_set = set(surviving)

    return {
        uid: (0.0 if uid in surviving_set else threshold)
        for uid in test_ids_list
    }


def filter_by_similarity(
    train_seqs: Dict[str, str],
    test_seqs:  Dict[str, str],
    threshold:  float,
    n_jobs:     int = 8,
) -> List[str]:
    """
    Keep test proteins that have NO train match at >= threshold.
    Uses cd-hit-2d for correct one-directional comparison.
    """
    if not test_seqs:
        return []
    if not train_seqs:
        return list(test_seqs.keys())

    max_identity = compute_max_identity_to_train(
        train_seqs, test_seqs, threshold, n_jobs
    )
    return [uid for uid, sim in max_identity.items() if sim < threshold]
