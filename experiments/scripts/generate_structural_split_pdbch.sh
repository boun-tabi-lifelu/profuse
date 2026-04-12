#!/bin/bash
#SBATCH --job-name=profuse_pdbch_structural_split
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%j.log
#SBATCH --time=05:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu-amd64
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/

set -euo pipefail

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data2
export XDG_CACHE_HOME=/stratch/lifelu/.cache/$USER

export TMPDIR=/tmp/profuse_tmp_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
chmod 755 $TMPDIR
# Clean up temp on exit
trap "rm -rf $TMPDIR" EXIT

cd ~/lab-repo/profuse
python -m pip install -U pip
pip install -e .

OUTPUT_TMP="$TMPDIR/pdbch_struct_subsets"
FINAL_OUTPUT="$PROFUSE_DATA_DIR/benchmarks/pdbch_struct_subsets"

mkdir -p "$OUTPUT_TMP" "$FINAL_OUTPUT"

# Download PDBCH dataset
profuse download-dataset --benchmark pdbch

# Create structural similarity split for PDBCH
profuse create-split structural_similarity \
  --dataset pdbch \
  --dataset-partition test \
  --dataset-similarity-partition train \
  --structures-dir "$PROFUSE_DATA_DIR/benchmarks/pdbch/pdb" \
  --output "$OUTPUT_TMP"

# Move the generated splits to the final output directory
cp -r "$OUTPUT_TMP"/. "$FINAL_OUTPUT"/
