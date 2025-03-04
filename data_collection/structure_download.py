import pandas as pd
import numpy as np
from graphein.ml import ProteinGraphDataset

if __name__ == "__main__":
    df = pd.read_csv("~/files_2024_06/filtered_go_annotations.csv")
    afdb_ids = df['ID']
    selected_pdb = df['PDB'].str.replace(' ', '', regex=True).str.split(';').explode().dropna().tolist()
    ds = ProteinGraphDataset(
        root="~/files_2024_06/structures",
        uniprot_ids=afdb_ids,
        pdb_codes=selected_pdb
    )