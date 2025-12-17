#!/bin/bash
#SBATCH --job-name=cafa_eval_validation
#SBATCH --mail-type=ALL
#SBATCH --output=logs/cafa_eval_%j.log
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=50G

set -euo pipefail

export PROFUSE_DATA_DIR=/users/omer.ornek/profuse_data

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR"

cd ~/profuse

# Install cafaeval if not already installed
pip install cafaeval

echo "========================================"
echo "Starting CAFA-eval validation"
echo "Date: $(date)"
echo "========================================"

# Note: Make sure you've manually copied these files to the server:
# - preds/submission.tsv (predictions)
# - data/benchmarks/profuse-cafa5/ground_truth_test.txt (already extracted)
# - data/benchmarks/profuse-cafa5/IA_computed.txt (already exists)
# - data/benchmarks/cafa5/go-basic.obo (already exists)

echo "Running cafaeval validation..."
python experiments/validate_with_cafaeval.py

echo "========================================"
echo "Validation completed successfully!"
echo "Date: $(date)"
echo "========================================"

# Show results
echo ""
echo "Results:"
cat validation_results/cafaeval_results.csv
