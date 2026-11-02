#!/usr/bin/env bash
# LatentFusion (clean store, BCE): 5-seed mean prediction per GO representation and aspect, scored with the
# Table S13 protocol (profuse-cafa5 directory GT, IA, seq_30 low-hom, --th-step 0.001): 9 eval jobs.
# Same averaging as the PFresGO/SPROF-GO 5-seed means (a missing (protein, term) counts as 0).
# Writes predictions/<run>_mean/ and eval_s13/<run>_mean/{All,subset_seq_30}.
OUT=/cta/users/guludogan/profuse/outputs/latentfusion_clean; B=/cta/users/guludogan/profuse/data/benchmarks
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH
one() {  # REP ASPECT
  local run=go_protein_go_fusion_$1_bce_${2,,} A=$2 mean csvs=()
  for s in 1 2 3 4 5; do csvs+=($OUT/predictions/${run}_seed$s/test/predictions_${A}_${run}_seed$s.csv); done
  mean=$OUT/predictions/${run}_mean/test/predictions_${A}_${run}_mean.csv
  local ev=$OUT/eval_s13/${run}_mean
  [[ -f $ev/subset_seq_30/metrics_best.csv ]] && return 0
  python - "$mean" "${csvs[@]}" <<'PY'
import os, shutil, sys
import pandas as pd
out, paths = sys.argv[1], sys.argv[2:]
scores = pd.concat(pd.read_csv(p) for p in paths)
mean = scores.groupby(["protein_id", "go_term_id"], as_index=False)["score"].sum()
mean["score"] /= len(paths)
os.makedirs(os.path.dirname(out), exist_ok=True)
mean.to_csv(out, index=False)
shutil.copy(paths[0].replace(".csv", ".go_terms_to_ids.json"), out.replace(".csv", ".go_terms_to_ids.json"))
PY
  mkdir -p $ev
  profuse benchmark run $B/profuse-cafa5 $mean --split test --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
    --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 --th-step 0.001 --n-cpu 4 \
    --save-dir $ev > $ev/eval.log 2>&1
  echo "$(date '+%F %T') ${run}_mean rc=$?"
}
export -f one; export OUT B
for rep in anc2vec sbert precomputed; do for A in BPO CCO MFO; do echo "$rep $A"; done; done | xargs -P 9 -L 1 bash -c 'one "$@"' _
