#!/bin/bash
#SBATCH --job-name=mmseqs2_profuse_cafa5_eval
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=2-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-cpu
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G

##SBATCH --gpus=1
##SBATCH --cpus-per-gpu=10
##SBATCH --mem-per-gpu=100G

set -euo pipefail

cd ~/profuse
python -m pip install -U pip
pip install -e .

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data/

# Set temporary directory to a location with execute permissions
export TMPDIR=/tmp/profuse_tmp_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# Clean up temp on exit
trap "rm -rf $TMPDIR" EXIT


echo "========================================"
echo "Starting MMseqs2 baseline evaluation - tpcafa5, icafa5"
echo "Date: $(date)"
echo "========================================"

# Download benchmarks if needed
profuse download-dataset --benchmark profuse-cafa5


GO_OBO="$PROFUSE_DATA_DIR/benchmarks/cafa5/go-basic.obo"


# Run evaluation
profuse benchmark run profuse-cafa5 submission-tpcafa5-icafa5.csv \
    --split test \
    --n-cpu 8 \
    --th-step 0.001 \
    --go-obo "$GO_OBO" \
    --save-dir results/mmseq2_tpcafa5_icafa5


echo ""
echo "========================================"
echo "Evaluation completed successfully!"
echo "Date: $(date)"
echo "========================================"

# ============================================
# Step 5: Extract key metrics to fill spreadsheet
# ============================================

# List generated files
echo ""
echo "Generated files:"
ls -lh results/mmseq2_tpcafa5_icafa5/

echo ""
echo "File contents:"
echo "- metrics_full.csv: All thresholds and metrics"
echo "- metrics_best_f.csv: Best F-score per aspect"
echo "- metrics_best_f_micro.csv: Best micro-averaged F-score"
echo "- metrics_best_s.csv: Best semantic similarity score"
echo "- metrics_best_f_w.csv: Best weighted F-score (if IA available)"
echo "- metrics_best_f_micro_w.csv: Best weighted micro F-score (if IA available)"
