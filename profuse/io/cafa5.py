import csv
from profuse.schema.core import ProteinDataset, ProteinRecord, GOAnnotation

def load_cafa5(path: str) -> ProteinDataset:
    """
    Load CAFA5 dataset from a tab-separated file.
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
        # Skip the header row
        next(reader, None)
        for row in reader:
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
