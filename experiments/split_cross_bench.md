# Interaction of split sensitivity and cross benchmark drift

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

export ROOT=$PWD
export DATASET_ID=profuse-cafa5-l-min10
export DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$DATASET_DIR/go-basic.obo
export BENCHMARK_ID=${DATASET_ID}_seqsim_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split sequence_similarity \
  --dataset $DATASET_DIR \
  --preserve-test \
  --thresholds 0.3 \
  --sequence-backend mmseqs \
  --seed 42 \
  --output $BENCHMARK_DIR


# CAFA5 random_tv exists, but create if missing.
[[ -d data/benchmarks/profuse-cafa5-l-min10_random_tv ]] || \
profuse create-split random \
  --dataset data/benchmarks/profuse-cafa5-l-min10 \
  --preserve-test \
  --seed 42 \
  --output data/benchmarks/profuse-cafa5-l-min10_random_tv

# Needed for the joint random-vs-seqsim drift comparison.
[[ -d data/benchmarks/profuse-cafa5-l-min10_seqsim_s30_tv ]] || \
profuse create-split sequence_similarity \
  --dataset data/benchmarks/profuse-cafa5-l-min10 \
  --preserve-test \
  --thresholds 0.3 \
  --sequence-backend mmseqs \
  --seed 42 \
  --output data/benchmarks/profuse-cafa5-l-min10_seqsim_s30_tv

cd /cta/users/guludogan/profuse

export ROOT=$PWD
export GPU=2
export EPOCHS=50

run_joint_drift () {
  local SPLIT_TAG="$1"
  local C3_ID="$2"
  local C5_ID="$3"

  for SEED in 1 2 3 4 5; do
    for CONDITION in ref_d3o3_min10 d3o3_to_d5o5_min10 ref_d5o5_min10; do
      for ASPECT in BPO CCO MFO; do
        echo "=== split=${SPLIT_TAG} seed=${SEED} condition=${CONDITION} aspect=${ASPECT} ==="

        CUDA_VISIBLE_DEVICES=$GPU \
        SEED=$SEED \
        CONDITION=$CONDITION \
        ASPECT=$ASPECT \
        EPOCHS=$EPOCHS \
        CAFA3_DATASET_ID=$C3_ID \
        CAFA5_DATASET_ID=$C5_ID \
        bash experiments/scripts/run/run_esm1b_mlp_cafa3_cafa5_drift.sh

        aspect_lc=$(echo "$ASPECT" | tr '[:upper:]' '[:lower:]')
        if [[ "$CONDITION" == "ref_d5o5_min10" && "$ASPECT" == "BPO" ]]; then
          head_preset=common_mlp_large
        else
          head_preset=common_mlp_deep
        fi

        run=esm1b_mlp_${head_preset}_${CONDITION}_seed${SEED}_${aspect_lc}

        mkdir -p predictions/${CONDITION}_${SPLIT_TAG}
        mkdir -p results/${CONDITION}_${SPLIT_TAG}

        cp -a predictions/${CONDITION}/${run} predictions/${CONDITION}_${SPLIT_TAG}/
        cp -a results/${CONDITION}/${run} results/${CONDITION}_${SPLIT_TAG}/
      done
    done
  done
}


run_joint_drift random_tv \
  profuse-cafa3-l-min10_random_tv \
  profuse-cafa5-l-min10_random_tv
  
run_joint_drift seqsim_s30_tv \
  profuse-cafa3-l-min10_seqsim_s30_tv \
  profuse-cafa5-l-min10_seqsim_s30_tv