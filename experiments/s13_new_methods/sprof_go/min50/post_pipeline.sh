#!/usr/bin/env bash
# min50: full-test inference per seed, seed mean, label diffusion, Table S13 scoring.
# usage: post_pipeline.sh ASPECT GPU MODEL_ROOT PRED_ROOT OUT_ROOT "SEEDS"
#   MODEL_ROOT/<run>/checkpoints/best_model.ckpt, run = sprof_go_esm1b_<aspect>_seed<N>
set -euo pipefail
ASPECT=$1; GPU=$2; MODEL_ROOT=$3; PRED_ROOT=$4; OUT_ROOT=$5; SEEDS=$6
MAIN=/cta/users/guludogan/profuse
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
B=$MAIN/data/benchmarks
BENCHMARK_ID=profuse-cafa5-l-min50
SRC=/cta/users/guludogan/profuse/outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50
GO_OBO=$B/cafa5/go-basic.obo; IA=$B/cafa5/IA.txt
INFER_DS=$MAIN/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test   # full test, X_1 ids restored
a=${ASPECT,,}
log() { echo "$(date '+%F %T') [$ASPECT] $*"; }

# 1) inference on the full test set (460/489/475 proteins)
for SEED in $SEEDS; do
  RUN=sprof_go_esm1b_rand_${a}_min50_seed${SEED}
  CSV=$PRED_ROOT/$RUN/test/predictions_${ASPECT}_${RUN}.csv
  [[ -f $CSV ]] && continue
  log "predict $RUN"
  CUDA_VISIBLE_DEVICES=$GPU python -m profuse.inference \
    inference.model_source=local inference.model_dir=$MODEL_ROOT/$RUN/checkpoints \
    inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
    inference.batch_size=64 inference.num_workers=4 inference.enforce_label_space_match=false \
    inference.output_csv=$CSV \
    +inference.dataset.source=$INFER_DS +inference.dataset.format=null +inference.dataset.dataset_name=null \
    +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$GO_OBO \
    +inference.dataset.aspect=$ASPECT +inference.dataset.transform_labels=true \
    +inference.dataset.dataset_type=sequence \
    hydra.run.dir=$OUT_ROOT/hydra/infer_$RUN > $OUT_ROOT/logs/infer_$RUN.log 2>&1
done

# 2) seed mean (a missing (protein, term) counts as 0) + label-map sidecar
MEAN_RUN=sprof_go_esm1b_rand_${a}_min50_mean
MEAN_CSV=$PRED_ROOT/$MEAN_RUN/test/predictions_${ASPECT}_${MEAN_RUN}.csv
log "average seeds: $SEEDS"
python - "$MEAN_CSV" $(for SEED in $SEEDS; do R=sprof_go_esm1b_rand_${a}_min50_seed${SEED}; echo $PRED_ROOT/$R/test/predictions_${ASPECT}_${R}.csv; done) <<'PY'
import os, shutil, sys
import pandas as pd
out, paths = sys.argv[1], sys.argv[2:]
scores = pd.concat(pd.read_csv(p) for p in paths)
mean = scores.groupby(["protein_id", "go_term_id"], as_index=False)["score"].sum()
mean["score"] /= len(paths)
os.makedirs(os.path.dirname(out), exist_ok=True)
mean.to_csv(out, index=False)
shutil.copy(paths[0].replace(".csv", ".go_terms_to_ids.json"), out.replace(".csv", ".go_terms_to_ids.json"))
print(f"{len(paths)} runs, {mean.protein_id.nunique()} proteins, {mean.go_term_id.nunique()} terms -> {out}")
PY

# 3) label diffusion over the proteins the model predicts on
DIFF_RUN=sprof_go_esm1b_rand_${a}_min50_mean_diffusion
WORK=$OUT_ROOT/diffusion/$ASPECT
mkdir -p $WORK
python - "$MEAN_CSV" "$INFER_DS/test_sequences.fasta" "$WORK/queries.fasta" <<'PY'
import sys
import pandas as pd
keep = set(pd.read_csv(sys.argv[1]).protein_id.astype(str))
n = 0
with open(sys.argv[3], "w") as out:
    write = False
    for line in open(sys.argv[2]):
        if line.startswith(">"):
            write = line[1:].split()[0] in keep
            n += write
        if write:
            out.write(line)
print(f"{n} query sequences")
PY
if [[ ! -f $WORK/train_records.pkl ]]; then
  log "build train+val DIAMOND reference"
  python -m profuse.baseline mode=train_eval baseline=label_diffusion baseline.prior_predictions=$MEAN_CSV \
    dataset=profuse-cafa5 dataset.source=$SRC dataset.format=null dataset.dataset_name=$BENCHMARK_ID \
    dataset.download_if_missing=false dataset.go_obo_path=$GO_OBO dataset.aspect=$ASPECT \
    exp_name=$DIFF_RUN baseline.work_dir=$WORK output_dir=$WORK/train_eval_pred \
    hydra.run.dir=$OUT_ROOT/hydra/diff_build_$ASPECT > $OUT_ROOT/logs/diffusion_build_$ASPECT.log 2>&1
fi
log "diffuse"
rm -f $PRED_ROOT/$DIFF_RUN/test/predictions_${ASPECT}_label_diffusion*.csv
python -m profuse.baseline mode=inference baseline=label_diffusion baseline.prior_predictions=$MEAN_CSV \
  dataset.fasta_path=$WORK/queries.fasta dataset.dataset_name=$BENCHMARK_ID dataset.aspect=$ASPECT \
  exp_name=$DIFF_RUN baseline.work_dir=$WORK output_dir=$PRED_ROOT/$DIFF_RUN/test \
  hydra.run.dir=$OUT_ROOT/hydra/diff_$ASPECT > $OUT_ROOT/logs/diffusion_$ASPECT.log 2>&1
DIFF_CSV=$PRED_ROOT/$DIFF_RUN/test/predictions_${ASPECT}_label_diffusion.csv

# 4) Table S13 as printed: unrestricted GT from the profuse-cafa5 directory (446/474/461 test
#    proteins; per_cell.csv in outputs/baselines_lowhom), IA-weighted, All + Low-hom (seq_30)
for pair in "mean:$MEAN_CSV" "mean_diffusion:$DIFF_CSV"; do
  METHOD=${pair%%:*}; PRED=${pair#*:}
  EVAL=$OUT_ROOT/eval/s13/$METHOD/$ASPECT
  mkdir -p $EVAL
  log "evaluate $METHOD"
  profuse benchmark run $B/profuse-cafa5 "$PRED" --split test \
    --go-obo $GO_OBO --ia-file $IA \
    --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
    --th-step 0.001 --n-cpu 4 --save-dir $EVAL > $EVAL/eval.log 2>&1
done
log "post pipeline done"
