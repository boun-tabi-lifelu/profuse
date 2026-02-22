#!/bin/bash

# =============================================================================
# DeepFRI (structural features) — Training + Benchmarking on PDBch
# Node features: amino-acid one-hot (23-dim)
# Edge weights:  Cα inter-residue distances
# =============================================================================

set -euo pipefail
cd ~/profuse

echo "========================================"
echo "NOTE: This script trains DeepFRI using only structural features (no ESM embeddings)"
echo "========================================"


echo "Downloading GO annotations for PDBch benchmark (if not already downloaded)..."
profuse download-dataset --go-version 2020-06-01

# ── Environment ──────────────────────────────────────────────────────────────
export PROFUSE_DATA_DIR=~/profuse/profuse_data/
export TMPDIR=/tmp/profuse_tmp_$$
export TEMP=$TMPDIR TMP=$TMPDIR
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "DeepFRI (structural) training on PDBch"
echo "Date: $(date)"
echo "========================================"

# ── MFO ──────────────────────────────────────────────────────────────────────
echo "[MFO] Training..."
python profuse/train.py \
    model=deepfri \
    dataset=pdb \
    dataset.aspect=MFO \
    exp_name=deepfri_struct_pdbch_mfo \
    trainer.max_epochs=100 \
    trainer.accelerator=auto \
    dataset.batch_size=32 \
    output_dir=predictions/pdbch/deepfri_struct \
    logger.offline=True

echo "[MFO] Training complete: $(date)"

echo "[MFO] Benchmarking..."
profuse benchmark run pdbch \
    predictions/pdbch/deepfri_struct/predictions_MFO_deepfri_struct_pdbch_mfo.csv \
    --n-cpu 8 \
    --go-obo "$PROFUSE_DATA_DIR/raw/go/2020-06-01/go-basic.obo" \
    --save-dir results/pdbch/deepfri_struct/mfo/

echo "[MFO] Benchmarking complete: $(date)"

# ── BPO ──────────────────────────────────────────────────────────────────────
echo "[BPO] Training..."
python profuse/train.py \
    model=deepfri \
    dataset=pdb \
    dataset.aspect=BPO \
    dataset.num_classes=1943 \
    exp_name=deepfri_struct_pdbch_bpo \
    trainer.max_epochs=100 \
    trainer.accelerator=auto \
    dataset.batch_size=32 \
    output_dir=predictions/pdbch/deepfri_struct \
    logger.offline=True

echo "[BPO] Training complete: $(date)"

echo "[BPO] Benchmarking..."
profuse benchmark run pdbch \
    predictions/pdbch/deepfri_struct/predictions_BPO_deepfri_struct_pdbch_bpo.csv \
    --n-cpu 8 \
    --go-obo "$PROFUSE_DATA_DIR/raw/go/2020-06-01/go-basic.obo" \
    --save-dir results/pdbch/deepfri_struct/bpo/

echo "[BPO] Benchmarking complete: $(date)"

# ── CCO ──────────────────────────────────────────────────────────────────────
echo "[CCO] Training..."
python profuse/train.py \
    model=deepfri \
    dataset=pdb \
    dataset.aspect=CCO \
    dataset.num_classes=320 \
    exp_name=deepfri_struct_pdbch_cco \
    trainer.max_epochs=100 \
    trainer.accelerator=auto \
    dataset.batch_size=32 \
    output_dir=predictions/pdbch/deepfri_struct \
    logger.offline=True

echo "[CCO] Training complete: $(date)"

echo "[CCO] Benchmarking..."
profuse benchmark run pdbch \
    predictions/pdbch/deepfri_struct/predictions_CCO_deepfri_struct_pdbch_cco.csv \
    --n-cpu 8 \
    --go-obo "$PROFUSE_DATA_DIR/raw/go/2020-06-01/go-basic.obo" \
    --save-dir results/pdbch/deepfri_struct/cco/

echo "[CCO] Benchmarking complete: $(date)"

echo "========================================"
echo "DeepFRI (structural) — ALL DONE"
echo "Date: $(date)"
echo "========================================"
