#!/bin/bash

# 1. Stop immediately if any command fails
set -euo pipefail

# 2. Go to project folder
cd ~/profuse

# 3. Install/Update dependencies
python -m pip install -U pip
pip install -e .

# 4. SET DATA DIRECTORY (Fixed)
export PROFUSE_DATA_DIR=~/profuse/profuse_data/

# 5. SET TEMP DIRECTORY (Fixed)
export TMPDIR=/tmp/profuse_tmp_$$
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# 6. Cleanup Trap
# Automatically deletes the temp folder when the script finishes
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "Starting MMseqs2 baseline evaluation - tpcafa5, icafa5"
echo "Date: $(date)"
echo "Running with Python: $(which python)"
echo "========================================"

# 7. Download Datasets
# This will now download files to ~/profuse_data/
profuse download-dataset --benchmark profuse-cafa5
profuse download-dataset --benchmark cafa5

GO_OBO="$PROFUSE_DATA_DIR/benchmarks/cafa5/go-basic.obo"

# 8. Run Evaluation
profuse benchmark run profuse-cafa5 predictions/mmseqs2/tpcafa5_icafa5/tpcafa5-icafa5.csv \
    --split test \
    --n-cpu 8 \
    --th-step 0.001 \
    --go-obo "$GO_OBO" \
    --save-dir results/mmseqs2_tpcafa5_icafa5

echo ""
echo "========================================"
echo "Evaluation completed successfully!"
echo "Date: $(date)"
echo "========================================"

# 9. List generated files
echo ""
echo "Generated files:"
ls -lh results/mmseqs2_tpcafa5_icafa5/