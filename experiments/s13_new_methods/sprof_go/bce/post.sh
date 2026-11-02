#!/usr/bin/env bash
# Post-processing for the SPROF-GO BCE runs, same commands as ../v2_random/post_pipeline.sh and
# ../../s13_new_methods/per_seed/run_per_seed.sh. Every prediction exists twice: <name> with the eval-time max
# constraint (MCM) and <name>_nomcm without (inference.apply_hierarchy_constraint=false, same checkpoint).
# usage: post.sh predict GPU BENCH ASPECT RUN   full-test inference, MCM on and off
#        post.sh diffuse BENCH ASPECT NAME      label diffusion of <NAME> -> <NAME>_diffusion
#        post.sh score ASPECT NAME              Table S13 scoring of <NAME> -> eval/s13/<NAME>
#        post.sh mean BENCH ASPECT              5-seed means (MCM on/off), their diffusion and scores
set -euo pipefail
MAIN=/cta/users/guludogan/profuse; T=$MAIN/outputs/sprof_go_esm1b/bce; B=$MAIN/data/benchmarks
P=$MAIN/predictions/sprof_go_esm1b_rand
GO_OBO=$B/cafa5/go-basic.obo; IA=$B/cafa5/IA.txt
INFER_DS=$MAIN/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test   # full test, X_1 ids restored
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
log() { echo "$(date '+%F %T') $*" >> $T/logs/status.txt; }
csv() { echo $P/$2/test/predictions_${1}_$2.csv; }  # ASPECT NAME
tag() { [[ $1 == min50 ]] && echo _min50 || true; }

predict() {  # GPU BENCH ASPECT RUN
  local GPU=$1 BENCH=$2 A=$3 RUN=$4 mcm name
  for mcm in true false; do
    name=$RUN$([[ $mcm == false ]] && echo _nomcm || true)
    [[ -f $(csv $A $name) ]] && continue
    CUDA_VISIBLE_DEVICES=$GPU python -m profuse.inference \
      inference.model_source=local inference.model_dir=$MAIN/models/profuse-cafa5-l-$BENCH/$A/$RUN/checkpoints \
      inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
      inference.batch_size=64 inference.num_workers=4 inference.enforce_label_space_match=false \
      inference.apply_hierarchy_constraint=$mcm inference.output_csv=$(csv $A $name) \
      +inference.dataset.source=$INFER_DS +inference.dataset.format=null +inference.dataset.dataset_name=null \
      +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$GO_OBO \
      +inference.dataset.aspect=$A +inference.dataset.transform_labels=true \
      +inference.dataset.dataset_type=sequence \
      hydra.run.dir=$T/hydra/infer_$name > $T/logs/infer_$name.log 2>&1
    log "predicted $name"
  done
}

diffuse() {  # BENCH ASPECT NAME; runs sharing a work dir rebuild its DIAMOND db, hence the lock
  local BENCH=$1 A=$2 NAME=$3
  local work=$MAIN/outputs/sprof_go_esm1b/$([[ $BENCH == min10 ]] && echo v2_random || echo min50)/diffusion/$A
  local out=$P/${NAME}_diffusion/test
  [[ -s $out/predictions_${A}_label_diffusion.csv ]] && return 0
  rm -f $out/predictions_${A}_label_diffusion*.csv
  flock $work/.diffusion.lock python -m profuse.baseline mode=inference baseline=label_diffusion \
    baseline.prior_predictions=$(csv $A $NAME) dataset.fasta_path=$work/queries.fasta \
    dataset.dataset_name=profuse-cafa5-l-$BENCH dataset.aspect=$A \
    exp_name=${NAME}_diffusion baseline.work_dir=$work output_dir=$out \
    hydra.run.dir=$T/hydra/diff_$NAME > $T/logs/diffusion_$NAME.log 2>&1
  log "diffused $NAME"
}

score() {  # ASPECT NAME; S13 as printed: unrestricted profuse-cafa5 directory GT, IA-weighted, All + Low-hom (seq_30)
  local A=$1 NAME=$2 E=$T/eval/s13/$2 pred
  [[ -f $E/All/metrics_best.csv && -f $E/subset_seq_30/metrics_best.csv ]] && return 0
  pred=$(csv $A $NAME); [[ $NAME == *_diffusion ]] && pred=$P/$NAME/test/predictions_${A}_label_diffusion.csv
  mkdir -p $E
  profuse benchmark run $B/profuse-cafa5 $pred --split test --go-obo $GO_OBO --ia-file $IA \
    --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
    --th-step 0.001 --n-cpu 4 --save-dir $E > $E/eval.log 2>&1
  log "scored $NAME"
}

mean() {  # BENCH ASPECT; a missing (protein, term) counts as 0
  local BENCH=$1 A=$2 a=${2,,} v run name
  run=sprof_go_esm1b_rand_${a}_bce$(tag $BENCH)
  for v in "" _nomcm; do
    name=${run}_mean$v
    if [[ ! -f $(csv $A $name) ]]; then
      python - $(csv $A $name) $(for s in 1 2 3 4 5; do csv $A ${run}_seed$s$v; done) <<'PY'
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
      log "averaged $name"
    fi
    diffuse $BENCH $A $name
    score $A $name
    score $A ${name}_diffusion
  done
}

"$@"
