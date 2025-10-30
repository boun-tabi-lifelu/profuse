#!/bin/bash
#SBATCH --job-name=blast_eval
#SBATCH --mail-type=ALL
#SBATCH --output=logs/eval_%j.log
#SBATCH --time=2-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-cpu
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data
export XDG_CACHE_HOME=/stratch/lifelu/.cache/$USER

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .

echo "========================================"
echo "Starting BLAST baseline evaluation"
echo "Date: $(date)"
echo "========================================"

# Run evaluation on CAFA5 training split
# This will automatically:
# 1. Download CAFA5 dataset if not present (~10-15 min first time)
# 2. Use bundled GO ontology and IA file from the benchmark
# 3. Evaluate predictions against training ground truth
# 4. Generate 6 output files (full metrics + 5 best files)

profuse benchmark run cafa5 predictions_blast_best_hit.csv \
  --split train \
  --n-cpu 8 \
  --th-step 0.01 \
  --save-dir results/cafa5_blast_baseline_train

echo "========================================"
echo "Evaluation completed successfully!"
echo "Date: $(date)"
echo "========================================"

# List generated files
echo ""
echo "Generated files:"
ls -lh results/cafa5_blast_baseline_train/

echo ""
echo "File contents:"
echo "- metrics_full.csv: All thresholds and metrics"
echo "- metrics_best_f.csv: Best F-score per aspect"
echo "- metrics_best_f_micro.csv: Best micro-averaged F-score"
echo "- metrics_best_s.csv: Best semantic similarity score"
echo "- metrics_best_f_w.csv: Best weighted F-score (if IA available)"
echo "- metrics_best_f_micro_w.csv: Best weighted micro F-score (if IA available)"
