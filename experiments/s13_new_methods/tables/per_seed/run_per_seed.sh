#!/usr/bin/env bash
# Per-seed Table S13 scores for the mean ± sd version of table_s13_cafa5_new_methods.
# 1) SPROF-GO label diffusion per seed (27 runs): min10 seeds 2-5 (seed 1 exists, their_code/compare.sh) and
#    min50 seeds 1-5, x 3 aspects. Same command as post_pipeline.sh, with the seed's predictions as prior and
#    the cached DIAMOND reference; runs sharing a work dir go one after another.
# 2) S13 scoring (66 jobs): SPROF-GO min10 diffusion seeds 2-5 (12), min50 seeds 1-5 without/with diffusion (30),
#    PFresGO SBERT/index seeds 2-5 (24). Already-scored seeds (SPROF-GO min10 plain, PFresGO anc2vec,
#    LatentFusion BCE, seed-1 runs) are read from their existing dirs by make_table_seeds.py.
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; P=$MAIN/predictions/sprof_go_esm1b_rand
S=$MAIN/outputs/sprof_go_esm1b; L=$MAIN/outputs/s13_new_methods/per_seed/logs; mkdir -p $L
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
log() { echo "$(date '+%F %T') $*" >> $L/status.txt; }

diffuse_stream() {  # BENCH(min10|min50) ASPECT SEEDS...
  local bench=$1 A=$2 a=${2,,}; shift 2
  local work=$S/$([[ $bench == min10 ]] && echo v2_random || echo min50)/diffusion/$A
  local bid=profuse-cafa5-l-$bench tag=$([[ $bench == min50 ]] && echo _min50)
  cd /cta/users/guludogan/profuse-sprof-go
  for s in "$@"; do
    local r=sprof_go_esm1b_rand_${a}${tag}_seed$s out=$P/sprof_go_esm1b_rand_${a}${tag}_seed${s}_diffusion/test
    [[ -s $out/predictions_${A}_label_diffusion.csv ]] && continue
    rm -f $out/predictions_${A}_label_diffusion*.csv
    python -m profuse.baseline mode=inference baseline=label_diffusion baseline.prior_predictions=$P/$r/test/predictions_${A}_$r.csv \
      dataset.fasta_path=$work/queries.fasta dataset.dataset_name=$bid dataset.aspect=$A \
      exp_name=${r}_diffusion baseline.work_dir=$work output_dir=$out \
      hydra.run.dir=$MAIN/outputs/s13_new_methods/per_seed/hydra/diff_${r} > $L/diffusion_$r.log 2>&1
    log "diffusion $r rc=$?"
  done
}
export -f diffuse_stream log; export MAIN B P S L
{ for A in BPO CCO MFO; do echo "min10 $A 2 3 4 5"; echo "min50 $A 1 2 3 4 5"; done; } | xargs -P 6 -L 1 bash -c 'diffuse_stream "$@"' _
log "diffusion done"

score() {  # PRED EVAL_DIR
  [[ -f $2/subset_seq_30/metrics_best.csv ]] && return 0
  mkdir -p $2
  profuse benchmark run $B/profuse-cafa5 $1 --split test --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
    --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
    --th-step 0.001 --n-cpu 4 --save-dir $2 > $2/eval.log 2>&1
  log "scored $2 rc=$?"
}
export -f score
{
  for A in BPO CCO MFO; do a=${A,,}
    for s in 2 3 4 5; do echo "$P/sprof_go_esm1b_rand_${a}_seed${s}_diffusion/test/predictions_${A}_label_diffusion.csv $S/v2_random/eval/s13/seed${s}_diffusion/$A"; done
    for s in 1 2 3 4 5; do r=sprof_go_esm1b_rand_${a}_min50_seed$s
      echo "$P/$r/test/predictions_${A}_$r.csv $S/min50/eval/s13/seed$s/$A"
      echo "$P/${r}_diffusion/test/predictions_${A}_label_diffusion.csv $S/min50/eval/s13/seed${s}_diffusion/$A"; done
    for rep in sbert index; do for s in 2 3 4 5; do r=pfresgo_esm1b_${rep}_${a}_seed$s
      echo "$MAIN/predictions/pfresgo_esm1b/$r/test/predictions_${A}_$r.csv $MAIN/outputs/pfresgo_esm1b/go_reps_5seed/eval/s13/seeds/$r"; done; done
  done
} | xargs -P 10 -L 1 bash -c 'score "$@"' _
log "all done"
