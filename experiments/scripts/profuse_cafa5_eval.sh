#!/bin/bash
#SBATCH --job-name=profuse_cafa5_eval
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

echo "========================================"
echo "Starting ProFuSE-CAFA5 evaluation with IC stratification"
echo "Date: $(date)"
echo "========================================"

# Run evaluation on ProFuSE-CAFA5 benchmark
# This will automatically:
# 1. Download profuse-cafa5 benchmark if not present
# 2. Use CAFA5 GO ontology from benchmark data
# 3. Evaluate predictions with IC-based term stratification
# 4. Generate plots for each IC bin (All, 0-5, 5-10, 10+)
# 5. Create PDF reports with comprehensive visualizations

profuse benchmark run profuse-cafa5 submission.csv \
  --n-cpu 8 \
  --th-step 0.01 \
  --go-obo "$PROFUSE_DATA_DIR/benchmarks/cafa5/go-basic.obo" \
  --term-filters "ic:0-5;ic:5-10;ic:10-max" \
  --filter-by-predictions true \
  --plot \
  --save-dir results/profuse_cafa5_term_filtered

echo "========================================"
echo "Evaluation completed successfully!"
echo "Date: $(date)"
echo "========================================"

# List generated structure
echo ""
echo "Generated directory structure:"
find results/profuse_cafa5_ic_stratified/term_filtered -type f -name "*.csv" -o -name "*.pdf" | head -20

echo ""
echo "Output structure:"
echo "results/profuse_cafa5_ic_stratified/term_filtered/"
echo "  ├── All/                    # Full evaluation"
echo "  │   ├── metrics_full.csv"
echo "  │   ├── metrics_best.csv"
echo "  │   └── plots/"
echo "  │       ├── pr_curves_*.png"
echo "  │       └── report.pdf"
echo "  ├── ic_0.0-5.0/            # Easy terms (IC 0-5)"
echo "  ├── ic_5.0-10.0/           # Medium terms (IC 5-10)"
echo "  └── ic_10.0-max/           # Hard terms (IC 10+)"
