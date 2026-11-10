#!/bin/bash
# Generate ESM-1b embeddings for the PDBch dataset at residue level.
# These embeddings are read by the StructGNN (ESM) model (model=structgnn_esm).
#
#   bash experiments/scripts/embed_pdbch_esm1b.sh
#
# Environment (paths relative to the repository root unless absolute):
#   PDBCH_DIR   PDBch benchmark (default: data/benchmarks_dep/PDBch)
#   OUTPUT_DIR  residue shards (default: data/embeddings/pdb_esm1b)
#   PYTHON_BIN  default: python

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PDBCH_DIR="${PDBCH_DIR:-data/benchmarks_dep/PDBch}"
OUTPUT_DIR="${OUTPUT_DIR:-data/embeddings/pdb_esm1b}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# We disable pooling to ensure we get residue-level [L, D] embeddings,
# and specify the output directory which the model config will later read.
"$PYTHON_BIN" profuse/embed_protein.py \
    dataset.dataset_name=pdbch \
    dataset.format=pdbch \
    dataset.source="$PDBCH_DIR" \
    dataset.dataset_type=structure \
    dataset.structure_raw_dir="$PDBCH_DIR/pdb" \
    dataset.structure_processed_dir="$PDBCH_DIR/pdb/processed/" \
    dataset.structure_build_if_missing=true \
    encoder=esm1b \
    embedding.level=residue \
    embedding.output_dir="$OUTPUT_DIR" \
    embedding.model_name=esm1b \
    embedding.push_to_hub=false \
    embedding.write_parquet=false
