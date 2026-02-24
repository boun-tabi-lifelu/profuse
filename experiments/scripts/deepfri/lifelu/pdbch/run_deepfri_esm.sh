#!/bin/bash

# =============================================================================
# DeepFRI (ESM residue embeddings) — Training + Benchmarking on PDBch
# Node features: ESM-2 residue embeddings (pre-computed)
# Edge weights:  Cα inter-residue distances
#
# PREREQUISITES:
#   Pre-computed ESM embeddings must exist. Generate them first with:
#     python profuse/features/extract_esm_residue.py \
#         --pdb-dir $PROFUSE_DATA_DIR/benchmarks/PDBch/cif \
#         --output-dir $PROFUSE_DATA_DIR/embeddings/esm2_8m/pdbch \
#         --model ESM-2-8M
#
#   Then update the `featuriser` override below to point to your embeddings.
# =============================================================================

set -euo pipefail
cd ~/profuse

echo "========================================"
echo "NOTE: This script trains DeepFRI using only ESM residue embeddings (no structural features)"
echo "Make sure you have pre-computed ESM embeddings and updated the ESM_EMB_DIR variable in this script!"
echo "========================================"


echo "Downloading GO annotations for PDBch benchmark (if not already downloaded)..."
profuse download-dataset --go-version 2020-06-01

# ── Environment ──────────────────────────────────────────────────────────────
export PROFUSE_DATA_DIR=~/profuse/data/
export TMPDIR=/tmp/profuse_tmp_$$
export TEMP=$TMPDIR TMP=$TMPDIR
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR" EXIT

# ── ESM embedding location ──────────────────────────────────────────────────
# Set this to the directory containing pre-computed ESM residue embeddings.
# Each protein should have a .pt file with shape (L, D).
ESM_EMB_DIR="${PROFUSE_DATA_DIR}/embeddings/pdb_esm1b/"
ESM_DIM=1280   # ESM-1B = 1280

echo "========================================"
echo "DeepFRI (ESM embeddings) training on PDBch"
echo "ESM embeddings from: ${ESM_EMB_DIR}"
echo "Date: $(date)"
echo "========================================"

# ── MFO ──────────────────────────────────────────────────────────────────────
echo "[MFO] Training..."
python profuse/train.py \
    model=deepfri_esm \
    dataset=pdb \
    dataset.aspect=MFO \
    exp_name=deepfri_esm1b_pdbch_mfo \
    trainer.max_epochs=100 \
    trainer.accelerator=auto \
    dataset.batch_size=32 \
    output_dir=predictions/pdbch/deepfri_esm1b \
    logger.offline=True

echo "[MFO] Training complete: $(date)"

echo "[MFO] Benchmarking..."
profuse benchmark run pdbch \
    predictions/pdbch/deepfri_esm1b/predictions_MFO_deepfri_esm1b_pdbch_mfo.csv \
    --n-cpu 8 \
    --go-obo "$PROFUSE_DATA_DIR/raw/go/2020-06-01/go-basic.obo" \
    --save-dir results/pdbch/deepfri_esm1b/mfo/

echo "[MFO] Benchmarking complete: $(date)"

# ── BPO ──────────────────────────────────────────────────────────────────────
echo "[BPO] Training..."
python profuse/train.py \
    model=deepfri_esm \
    dataset=pdb \
    dataset.aspect=BPO \
    dataset.num_classes=1943 \
    exp_name=deepfri_esm1b_pdbch_bpo \
    trainer.max_epochs=100 \
    trainer.accelerator=auto \
    dataset.batch_size=32 \
    output_dir=predictions/pdbch/deepfri_esm1b_pdbch_bpo  \
    logger.offline=True

echo "[BPO] Training complete: $(date)"

echo "[BPO] Benchmarking..."
profuse benchmark run pdbch \
    predictions/pdbch/deepfri_esm1b/predictions_BPO_deepfri_esm1b_pdbch_bpo.csv \
    --n-cpu 8 \
    --go-obo "$PROFUSE_DATA_DIR/raw/go/2020-06-01/go-basic.obo" \
    --save-dir results/pdbch/deepfri_esm1b/bpo/

echo "[BPO] Benchmarking complete: $(date)"

# ── CCO ──────────────────────────────────────────────────────────────────────
echo "[CCO] Training..."
python profuse/train.py \
    model=deepfri_esm \
    dataset=pdb \
    dataset.aspect=CCO \
    dataset.num_classes=320 \
    exp_name=deepfri_esm1b_pdbch_cco \
    trainer.max_epochs=100 \
    trainer.accelerator=auto \
    dataset.batch_size=32 \
    output_dir=predictions/pdbch/deepfri_esm1b_pdbch_cco \
    logger.offline=True

echo "[CCO] Training complete: $(date)"

echo "[CCO] Benchmarking..."
profuse benchmark run pdbch \
    predictions/pdbch/deepfri_esm1b/predictions_CCO_deepfri_esm1b_pdbch_cco.csv \
    --n-cpu 8 \
    --go-obo "$PROFUSE_DATA_DIR/raw/go/2020-06-01/go-basic.obo" \
    --save-dir results/pdbch/deepfri_esm1b/cco/

echo "[CCO] Benchmarking complete: $(date)"

echo "========================================"
echo "DeepFRI (ESM embeddings) — ALL DONE"
echo "Date: $(date)"
echo "========================================"
