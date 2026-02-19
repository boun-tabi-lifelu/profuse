#!/bin/bash
# Generate ESM-2 embeddings for the PDB dataset at residue level.
# These embeddings are required by the deepfri_esm model pipeline.

# We disable pooling to ensure we get residue-level [L, D] embeddings,
# and specify the output directory which the model config will later read.
conda run -n profuse python -m profuse.embed_protein \
    dataset=pdb \
    encoder=esm \
    pooling=null \
    embedding.level=residue \
    embedding.output_dir=data/embeddings/pdb_esm2_8m \
    embedding.model_name=esm2_8m \
    embedding.push_to_hub=false \
    embedding.write_parquet=false
