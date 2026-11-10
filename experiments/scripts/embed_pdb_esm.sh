#!/bin/bash
# Generate ESM-1b embeddings for the PDBch dataset at residue level.
# These embeddings are read by the StructGNN (ESM) model (model=structgnn_esm).

# We disable pooling to ensure we get residue-level [L, D] embeddings,
# and specify the output directory which the model config will later read.
python profuse/embed_protein.py \
    dataset.dataset_name=pdbch \
    dataset.format=pdbch \
    dataset.source=data/benchmarks_dep/PDBch \
    dataset.dataset_type=structure \
    dataset.structure_raw_dir=data/benchmarks_dep/PDBch/pdb \
    dataset.structure_processed_dir=data/benchmarks_dep/PDBch/pdb/processed/ \
    dataset.structure_build_if_missing=true \
    encoder=esm1b \
    embedding.level=residue \
    embedding.output_dir=data/embeddings/pdb_esm1b \
    embedding.model_name=esm1b \
    embedding.push_to_hub=false \
    embedding.write_parquet=false
