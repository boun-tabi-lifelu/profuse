#!/bin/bash

# Master script to run all DeepGOPlus experiments on CAFA3
# This runs all training, baseline, and ensemble experiments sequentially

# 1. Stop on errors
set -euo pipefail

# 2. Go to project folder
cd ~/profuse

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "========================================"
echo "Starting CAFA3 DeepGOPlus Full Pipeline"
echo "Date: $(date)"
echo "========================================"

# Step 1: Train DeepGOPlus (Vanilla)
echo ""
echo "========== STEP 1: DeepGOPlus Vanilla =========="
bash "$SCRIPT_DIR/run_deepgoplus_vanilla.sh"

# Step 2: Train DeepGOPlus (Support=50)
echo ""
echo "========== STEP 2: DeepGOPlus Support=50 =========="
bash "$SCRIPT_DIR/run_deepgoplus_s50.sh"

# Step 3: Run MMseqs2 baseline (already exists)
echo ""
echo "========== STEP 3: MMseqs2 Baseline =========="
bash "$SCRIPT_DIR/run_tcafa3_icafa3.sh"

# Step 4: Run Diamond baseline
echo ""
echo "========== STEP 4: Diamond Baseline =========="
bash "$SCRIPT_DIR/run_diamond_baseline.sh"

# Step 5: Ensemble with MMseqs2
echo ""
echo "========== STEP 5: Ensemble with MMseqs2 =========="
bash "$SCRIPT_DIR/run_ensemble_mmseqs2.sh"

# Step 6: Ensemble with Diamond
echo ""
echo "========== STEP 6: Ensemble with Diamond =========="
bash "$SCRIPT_DIR/run_ensemble_diamond.sh"

echo ""
echo "========================================"
echo "CAFA3 DeepGOPlus Full Pipeline Completed!"
echo "Date: $(date)"
echo "========================================"
echo ""
echo "Summary of completed steps:"
echo "  1. DeepGOPlus (Vanilla) - all aspects"
echo "  2. DeepGOPlus (Support=50) - all aspects"
echo "  3. MMseqs2 baseline - all aspects"
echo "  4. Diamond baseline - all aspects"
echo "  5. Ensemble DeepGOPlus + MMseqs2 - all aspects"
echo "  6. Ensemble DeepGOPlus + Diamond - all aspects"
echo ""
echo "Results are in models/cafa3/{ASPECT}/"
