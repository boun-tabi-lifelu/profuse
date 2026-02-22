import logging
from profuse.data.io.pdbch import load_pdbch
from profuse.data.modules.structure_dataset import StructureDataset
import os
import shutil
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)

# Test environment cleanup to force fresh extraction
pdb_dir = Path("data/benchmarks/PDBch/pdb")
if pdb_dir.exists():
    print(f"Removing old flat PDB directory: {pdb_dir}")
    shutil.rmtree(pdb_dir)

print("Loading PDBch dataset...")
dataset = load_pdbch("data/benchmarks/PDBch")
print(f"Loaded {len(dataset.records)} records.")

# Check structure mappings
valid_structs = sum(1 for rec in dataset.records.values() for st in rec.structures.values() if st.path is not None)
print(f"Found {valid_structs} valid structure paths.")

# Test StructureDataset
print("Initializing StructureDataset...")
ds = StructureDataset(
    records=list(dataset.records.values())[:10],
    device="cpu",
    raw_dir="data/benchmarks/PDBch/pdb",
    processed_dir="data/benchmarks/PDBch/graphs",
    build_if_missing=False
)
print(f"StructureDataset initialized with {len(ds)} items.")
