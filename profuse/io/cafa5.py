import csv
from typing import Optional
from profuse.schema.core import ProteinDataset, ProteinRecord, GOAnnotation

def load_cafa5(path: str) -> ProteinDataset:
    """
    Load CAFA5 dataset from a tab-separated file.
    Handles both headered and headerless files.

    CAFA5 dataset is a tab-separated file with the following columns:
    - Entry ID UniProt ID
    - term: GO term ID
    - aspect: Ontology aspect (MFO, BPO, CCO)

    Args:
        path (str): Path to the CAFA5 dataset file.
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA5 dataset.
    """
    dataset = ProteinDataset()
    with open(path, "r") as f:
        reader = csv.reader(f, delimiter="\t")
        first_row: Optional[list[str]] = next(reader, None)

        # Check if first row is a header (e.g., contains strings like "aspect" or "term")
        is_header = first_row and any(col.lower() in {"aspect", "term", "go term id", "entry id"} for col in first_row)
        
        if not is_header and first_row:
            rows = [first_row]  # Treat first row as data
        else:
            rows = []

        rows.extend(reader)

        for row in rows:
            if len(row) != 3:
                continue
            uid, go_id, aspect = row[:3]
            if uid not in dataset.records:
                dataset.records[uid] = ProteinRecord(uid=uid, sequence="", go_annotations=[])
            dataset.records[uid].go_annotations.append(GOAnnotation(term_id=go_id, aspect=aspect))
    
    return dataset

def write_cafa5(dataset: ProteinDataset, path: str):
    """
    Write CAFA5 dataset to a tab-separated file.
    CAFA5 dataset is a tab-separated file with the following columns:
    - Entry ID: UniProt ID
    - term: GO term ID
    - aspect: Ontology aspect (MFO, BPO, CCO)
    Args:
        dataset (ProteinDataset): ProteinDataset object containing the CAFA5 dataset.
        path (str): Path to the output CAFA5 dataset file.
    Returns:
        None
    """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        # Write header row
        writer.writerow(["Entry ID", "term", "aspect"])
        for uid, rec in dataset.records.items():
            for ann in rec.go_annotations:
                writer.writerow([uid, ann.term_id, ann.aspect])
