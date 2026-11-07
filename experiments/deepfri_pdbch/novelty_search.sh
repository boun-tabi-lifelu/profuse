#!/usr/bin/env bash
# Search every PDBch test chain against ALL training chains with the Foldseek baseline's settings (k=300 -> max-seqs
# 310, E-value 1e-3, sensitivity 9.5). make_novelty_subset.py turns the hits into the structural-novelty subset.
# ~15 min with 24 threads. Writes $OUT/struct_novelty/hits_k300.m8.
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" "$HERE/stage_structures.py"
cd "$OUT/struct_novelty"
[[ -f train_db.dbtype ]] || "$FOLDSEEK" createdb train train_db --threads 16 > createdb.log 2>&1
"$FOLDSEEK" easy-search test train_db hits_k300.m8 tmp_k300 -s 9.5 --max-seqs 310 -e 1e-3 --threads 24 \
  --format-output query,target,pident,alntmscore,qtmscore,ttmscore,evalue > search_k300.log 2>&1
echo "SEARCH done $(date '+%F %T')"
