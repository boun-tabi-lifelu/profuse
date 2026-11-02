#!/usr/bin/env bash
# PFresGO-ESM1b: full-test inference per seed, seed mean, Table S13 scoring. PFresGO has no
# label-diffusion step, so only the 5-seed mean is scored.
# usage: post_pipeline.sh ASPECT GPU "SEEDS"
#   models: models/<BENCHMARK_ID>/<ASPECT>/pfresgo_esm1b_<aspect>_seed<N>
#   env: BENCHMARK_ID (default profuse-cafa5-l-min10), SRC (dataset dir, default data/benchmarks/<BENCHMARK_ID>)
set -euo pipefail
ASPECT=$1; GPU=$2; SEEDS=$3
MAIN=/cta/users/guludogan/profuse
O=$MAIN/outputs/pfresgo_esm1b
cd /cta/users/guludogan/profuse-pfresgo
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
B=$MAIN/data/benchmarks
GO_OBO=$B/cafa5/go-basic.obo; IA=$B/cafa5/IA.txt
BENCHMARK_ID=${BENCHMARK_ID:-profuse-cafa5-l-min10}
SRC=${SRC:-$B/$BENCHMARK_ID}
RES_STORE=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
MODEL_ROOT=$MAIN/models/$BENCHMARK_ID/$ASPECT
PRED_ROOT=$MAIN/predictions/pfresgo_esm1b
a=${ASPECT,,}
log() { echo "$(date '+%F %T') [$ASPECT] $*"; }

# Predict on the training benchmark's test split (446/474/461 proteins). It is exactly the
# protein set Table S13 scores (the profuse-cafa5 directory GT; checked 2026-10-18), and its label
# space is the model's. The SPROF-GO pipeline predicts on the 460/489/475-protein full test set
# instead, but on main a ProteinGOFusion bound to another dataset takes that dataset's label map
# as its GO queries.
# main does not save the loader-side featuriser of featurize_in_dataloader runs, so pass it here.
predict() {  # RUN_DIR CSV LOG
  CUDA_VISIBLE_DEVICES=$GPU python -m profuse.inference \
    inference.model_source=local inference.model_dir=$1 inference.model_filename=checkpoints/best_model.ckpt \
    inference.source=dataset inference.split=test inference.batch_size=32 inference.num_workers=4 \
    inference.device=cuda inference.map_location=cuda:0 \
    inference.output_csv=$2 \
    +inference.dataset.source=$SRC +inference.dataset.format=null +inference.dataset.dataset_name=$BENCHMARK_ID \
    +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$GO_OBO \
    +inference.dataset.aspect=$ASPECT +inference.dataset.featurize_in_dataloader=true \
    +inference.dataset.input_featuriser._target_=profuse.features.featurizer.ProteinFeaturizer \
    +inference.dataset.input_featuriser.cfg._target_=profuse.features.featurizer.ProteinFeaturizerConfig \
    +inference.dataset.input_featuriser.cfg.mode=sequence \
    +inference.dataset.input_featuriser.cfg.trim_residue_to_sequence=true \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg._target_=profuse.features.precomputed_config.PrecomputedEmbeddingConfig \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.feature_key=esm1b \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.level=residue \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.backend=memmap \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.cache_dir=$RES_STORE \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.base_name=embeddings \
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.build_if_missing=false \
    hydra.run.dir=$O/hydra/infer_$(basename $1) > $3 2>&1
}
[[ "${PREDICT_ONLY:-}" == 1 ]] && { predict "$4" "$5" "$6"; exit; }

# 1) inference on the test split
for SEED in $SEEDS; do
  RUN=pfresgo_esm1b_${a}_seed${SEED}
  CSV=$PRED_ROOT/$RUN/test/predictions_${ASPECT}_${RUN}.csv
  [[ -f $CSV ]] && continue
  log "predict $RUN"
  predict $MODEL_ROOT/$RUN $CSV $O/logs/infer_$RUN.log
done

# 2) seed mean (a missing (protein, term) counts as 0) + label-map sidecar
MEAN_RUN=pfresgo_esm1b_${a}_mean
MEAN_CSV=$PRED_ROOT/$MEAN_RUN/test/predictions_${ASPECT}_${MEAN_RUN}.csv
log "average seeds: $SEEDS"
python - "$MEAN_CSV" $(for SEED in $SEEDS; do R=pfresgo_esm1b_${a}_seed${SEED}; echo $PRED_ROOT/$R/test/predictions_${ASPECT}_${R}.csv; done) <<'PY'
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

# 3) Table S13 as printed: unrestricted GT from the profuse-cafa5 directory (446/474/461 test
#    proteins; per_cell.csv in outputs/baselines_lowhom), IA-weighted, All + Low-hom (seq_30)
EVAL=$O/eval/s13/mean/$ASPECT
if [[ -f $EVAL/All/metrics_best.csv && -f $EVAL/subset_seq_30/metrics_best.csv ]]; then
  log "already scored: $EVAL"; exit 0
fi
mkdir -p $EVAL
log "evaluate mean"
profuse benchmark run $B/profuse-cafa5 "$MEAN_CSV" --split test \
  --go-obo $GO_OBO --ia-file $IA \
  --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
  --th-step 0.001 --n-cpu 4 --save-dir $EVAL > $EVAL/eval.log 2>&1
log "post pipeline done"
