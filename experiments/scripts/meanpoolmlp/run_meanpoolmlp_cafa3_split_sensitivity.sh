#!/usr/bin/env bash

# MeanPoolMLP (ESM-1b protein means) on the CAFA3 train/validation repartitions:
# train each aspect, predict the test set and score it, as in
# experiments/paper_reproduction.md (MeanPoolMLP on CAFA3, Inference, Evaluation). Guide:
# experiments/cafa3_split_sensitivity.md.
#
#   [SEED=1] bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
#   DRY_RUN=1 SEED=1 ASPECTS=MFO bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
#
# Environment (paths relative to the repository root unless absolute):
#   SEED             seed of the runs; empty (default): no seed= is passed
#   ASPECTS          default "MFO BPO CCO"
#   RELEASES         releases to run, default the four repartitions
#                    profuse-cafa3-L-min{10,50}_{random,seqsim_s30}_tv
#   RELEASE_ROOT     the unpacked release archives (default data/releases)
#   TRAIN_VIEWS      train/validation views of the releases, created here when
#                    missing (default data/train_views)
#   CAFA3_EMBED_DIR  ESM-1b protein store (default data/embeddings/cafa3-esm1b-all-residuemean)
#   EPOCHS (50), N_CPU (4, scoring), PYTHON_BIN (python), DRY_RUN=1 (print the commands)
# Select the GPU with CUDA_VISIBLE_DEVICES.
#
# Head: [512, 512] on min10 and [512] on min50, dropout 0.1. Runs are named
# meanpoolmlp_<release>_<aspect>[_seed<N>] and write
#   models/<release>/<ASPECT>/<run>/, predictions/<release>/<run>/predictions_<ASPECT>.csv,
#   results/<release>/<run>/<ASPECT>/{All,subset_seq_30}/metrics_best.csv.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"
ensure_repo_root

PYTHON_BIN="$(resolve_python_cmd)"
if command -v profuse >/dev/null 2>&1; then PROFUSE_CMD=(profuse); else PROFUSE_CMD=("${PYTHON_BIN}" -m profuse.cli); fi

SEED="${SEED:-}"
read -r -a ASPECTS <<< "${ASPECTS:-MFO BPO CCO}"
read -r -a RELEASES <<< "${RELEASES:-profuse-cafa3-L-min10_random_tv profuse-cafa3-L-min10_seqsim_s30_tv profuse-cafa3-L-min50_random_tv profuse-cafa3-L-min50_seqsim_s30_tv}"
RELEASE_ROOT="${RELEASE_ROOT:-data/releases}"
TRAIN_VIEWS="${TRAIN_VIEWS:-data/train_views}"
CAFA3_EMBED_DIR="${CAFA3_EMBED_DIR:-data/embeddings/cafa3-esm1b-all-residuemean}"
EPOCHS="${EPOCHS:-50}"
N_CPU="${N_CPU:-4}"
export PYTHONUNBUFFERED=1

for RELEASE in "${RELEASES[@]}"; do
  REL_DIR="${RELEASE_ROOT}/${RELEASE}"
  VIEW="${TRAIN_VIEWS}/${RELEASE}"
  GO_OBO="${REL_DIR}/go.obo"
  [[ -d "${REL_DIR}" || "${DRY_RUN:-0}" == "1" ]] || die "Missing release: ${REL_DIR}"

  case "${RELEASE}" in
    *min10*) HIDDEN='[512,512]' ;;
    *min50*) HIDDEN='[512]' ;;
    *) die "Cannot choose a head for ${RELEASE} (expected min10 or min50 in its name)" ;;
  esac

  # Train/validation view: the release without its test files, so that the
  # label space comes from the training data.
  if [[ ! -d "${VIEW}" && "${DRY_RUN:-0}" != "1" ]]; then
    mkdir -p "${VIEW}"
    for f in "${REL_DIR}"/train* "${REL_DIR}"/val* "${REL_DIR}"/*.obo; do
      ln -sf "$(realpath "${f}")" "${VIEW}/"
    done
  fi

  for ASPECT in "${ASPECTS[@]}"; do
    RUN="meanpoolmlp_${RELEASE}_${ASPECT,,}${SEED:+_seed${SEED}}"
    RUN_DIR="${REPO_ROOT}/models/${RELEASE}/${ASPECT}/${RUN}"
    PRED="${REPO_ROOT}/predictions/${RELEASE}/${RUN}/predictions_${ASPECT}.csv"
    log "${RELEASE} / ${ASPECT} / ${RUN} (head ${HIDDEN})"

    run_cmd "${PYTHON_BIN}" -m profuse.train \
      model=esm_precomputed_preset \
      dataset=cafa3 \
      dataset.source="${VIEW}" \
      dataset.format=null \
      dataset.dataset_name="${RELEASE}" \
      dataset.download_if_missing=false \
      dataset.go_obo_path="${GO_OBO}" \
      dataset.aspect="${ASPECT}" \
      model.aspect="${ASPECT}" \
      model.featuriser.precomputed_cfg.manifest_path="${CAFA3_EMBED_DIR}/manifest.json" \
      model.featuriser.precomputed_cfg.cache_dir="${CAFA3_EMBED_DIR}" \
      model.featuriser.precomputed_cfg.local_dir="${CAFA3_EMBED_DIR}" \
      model.head.hidden_dims="${HIDDEN}" \
      model.head.dropout=0.1 \
      trainer.max_epochs="${EPOCHS}" \
      ${SEED:+seed="${SEED}"} \
      exp_name="${RUN}" \
      hydra.run.dir="${RUN_DIR}" \
      test=false

    run_cmd "${PYTHON_BIN}" -m profuse.inference \
      inference.model_source=local \
      inference.model_dir="${RUN_DIR}/checkpoints" \
      inference.model_filename=best_model.ckpt \
      inference.source=dataset \
      inference.split=test \
      inference.enforce_label_space_match=false \
      inference.output_csv="${PRED}" \
      +inference.dataset.source="${REL_DIR}" \
      +inference.dataset.format=null \
      +inference.dataset.dataset_name=null \
      +inference.dataset.download_if_missing=false \
      +inference.dataset.go_obo_path="${GO_OBO}" \
      +inference.dataset.aspect="${ASPECT}" \
      +inference.dataset.transform_labels=true \
      +inference.dataset.dataset_type=sequence

    run_cmd "${PROFUSE_CMD[@]}" evaluate \
      "${REL_DIR}/test_annotations.tsv" \
      "${PRED}" \
      --go-obo "${GO_OBO}" \
      --ia-file "${REL_DIR}/IA.txt" \
      --test-subset-manifest "${REL_DIR}/test.csv" \
      --test-subset seq_30 \
      --th-step 0.001 \
      --exclude-generic True \
      --allow-orphans False \
      --n-cpu "${N_CPU}" \
      --save-dir "${REPO_ROOT}/results/${RELEASE}/${RUN}/${ASPECT}"
  done
done
