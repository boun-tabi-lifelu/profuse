#!/bin/bash
# Generate ESM-2 embeddings for the PDB dataset at residue level.
# These embeddings are required by the deepfri_esm model pipeline.

# We disable pooling to ensure we get residue-level [L, D] embeddings,
# and specify the output directory which the model config will later read.
python profuse/embed_protein.py \
    dataset.dataset_name=pdbch \
    dataset.format=pdb \
    dataset.source=data/benchmarks/PDBch \
    dataset.dataset_type=structure \
    dataset.structure_raw_dir=data/benchmarks/PDBch/pdb \
    dataset.structure_processed_dir=data/benchmarks/PDBch/pdb/processed/ \
    dataset.structure_build_if_missing=true \
    encoder=esm \
    embedding.level=residue \
    embedding.output_dir=data/embeddings/pdb_esm2_650m \
    embedding.model_name=esm2_650m \
    embedding.push_to_hub=false \
    embedding.write_parquet=false
