#!/bin/bash
#SBATCH --job-name=export_gt
#SBATCH --mail-type=ALL
#SBATCH --output=logs/export_gt_%j.log
#SBATCH --time=0-01:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-cpu
#SBATCH --container-mounts /users/omer.ornek:/users/omer.ornek
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

export PROFUSE_DATA_DIR=/users/omer.ornek/profuse_data
export XDG_CACHE_HOME=/users/omer.ornek/.cache

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .

# Download benchmarks if needed
profuse download-dataset --benchmark profuse-cafa5

echo "========================================"
echo "Extracting ground truth"
echo "Date: $(date)"
echo "========================================"

# Extract ground truth for test split
python experiments/extract_ground_truth.py \
  --benchmark profuse-cafa5 \
  --split test \
  --output results/ground_truth_test.txt

echo "========================================"
echo "Extraction completed successfully!"
echo "Date: $(date)"
echo "========================================"

# Show file info
echo ""
echo "Ground truth file:"
ls -lh results/ground_truth_test.txt
wc -l results/ground_truth_test.txt
echo ""
echo "First 10 lines:"
head -10 results/ground_truth_test.txt
