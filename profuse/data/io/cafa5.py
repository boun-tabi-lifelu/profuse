import csv
import pandas as pd
from Bio import SeqIO
from pathlib import Path
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
from tqdm import tqdm
from collections import defaultdict
from typing import Optional
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation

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
    path = Path(path)
    fasta_file = path / "Train" / "train_sequences.fasta"
    go_term_file = path / "Train" / "train_terms.tsv"
    taxonomy_file = path / "Train" / "train_taxonomy.tsv"
  
    # Load sequences
    seq_records = {rec.id: str(rec.seq) for rec in SeqIO.parse(fasta_file, "fasta")}

    # Load annotations
    terms_df = pd.read_csv(go_term_file, sep="\t")
    taxonomy_df = pd.read_csv(taxonomy_file, sep="\t")


    uid_to_go = defaultdict(list)
    for uid, term, aspect in tqdm(zip(terms_df["EntryID"], terms_df["term"], terms_df["aspect"]), desc="Building GO annotations"):
        if isinstance(term, str) and term.startswith("GO:") and aspect in ["MFO", "BPO", "CCO"]:
            uid_to_go[uid].append(GOAnnotation(term_id=term, aspect=aspect))
        else: 
            print(f"Skipping row: {uid}, {term}, {aspect}")

    uid_to_tax = dict(zip(taxonomy_df["EntryID"], zip(taxonomy_df["taxonomyID"])))

    records = {}
    for uid, sequence in tqdm(seq_records.items(), desc="Building records"):
        go_annots = uid_to_go.get(uid, [])
        taxon_id = uid_to_tax.get(uid, (None))
        records[uid] = ProteinRecord(
            uid=uid,
            sequence=sequence,
            go_annotations=go_annots,
            taxon_id=taxon_id,
            metadata={"split": "train"}
        )
    return ProteinDataset(records)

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
