#!/bin/bash
#SBATCH --job-name=mmseqs2_eval
#SBATCH --mail-type=ALL
#SBATCH --output=logs/eval_%j.log
#SBATCH --time=2-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-cpu
#SBATCH --container-mounts /users/omer.ornek:/users/omer.ornek
#SBATCH --cpus-per-task=8
#SBATCH --mem=50G

set -euo pipefail

export PROFUSE_DATA_DIR=/users/omer.ornek/profuse_data
export XDG_CACHE_HOME=/users/omer.ornek/.cache

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .

# Download benchmarks if needed
profuse download-dataset --benchmark profuse-cafa5
profuse download-dataset --benchmark cafa5

echo "========================================"
echo "Starting MMseqs2 baseline evaluation"
echo "Date: $(date)"
echo "========================================"

# Run evaluation on CAFA5 test split
# Uses profuse-cafa5 benchmark for data and cafa5 benchmark for GO OBO file

profuse benchmark run profuse-cafa5 mmseqs2_predictions.csv \
  --split test \
  --n-cpu 8 \
  --th-step 0.001 \
  --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa5/go-basic.obo \
  --save-dir results/cafa5_mmseqs2_baseline_test

echo "========================================"
echo "Evaluation completed successfully!"
echo "Date: $(date)"
echo "========================================"

# List generated files
echo ""
echo "Generated files:"
ls -lh results/cafa5_mmseqs2_baseline_test/

echo ""
echo "File contents:"
echo "- metrics_full.csv: All thresholds and metrics"
echo "- metrics_best_f.csv: Best F-score per aspect"
echo "- metrics_best_f_micro.csv: Best micro-averaged F-score"
echo "- metrics_best_s.csv: Best semantic similarity score"
echo "- metrics_best_f_w.csv: Best weighted F-score (if IA available)"
echo "- metrics_best_f_micro_w.csv: Best weighted micro F-score (if IA available)"
