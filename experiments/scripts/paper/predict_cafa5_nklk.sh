#!/usr/bin/env bash
# Predict the CAFA 5 NK+LK targets of one aspect with one trained run (the paper's CAFA 5 predictions).
#
# usage: experiments/scripts/paper/predict_cafa5_nklk.sh FAMILY RUN_DIR ASPECT OUT_CSV [extra inference overrides...]
#   FAMILY  residue   ESM-1b residues read in the dataloader (ProteinCNN (ESM), AttnPoolMLP, CrossAttnFusion)
#           protein   model-level protein-mean featuriser (MeanPoolMLP, LatentFusion)
#           sequence  no precomputed features (ProteinCNN (One-hot))
#   RUN_DIR a run directory of Section 3 (checkpoints/best_model.ckpt, checkpoints/config.yaml, go_terms_to_ids.json)
# environment (paths relative to the repository root, the working directory):
#   NKLK    output of build_cafa5_nklk_inputs.py (default cafa5_nklk): dataset/, store/residue-memmap, store/residuemean
#   OBO     GO release of the models (default data/benchmarks/cafa5/go-basic.obo)
#   PYTHON  interpreter of the profuse environment (default python)
#
# The run's saved config names the training feature stores, which do not hold the 1,546 targets outside profuse-cafa5.
# The script therefore predicts from an inference copy of the run ($NKLK/infer_runs/<ASPECT>_<run>: checkpoint
# symlinked, label maps copied) whose saved featuriser configs point at the target stores: residue level ->
# store/residue-memmap, protein level -> store/residuemean (build_if_missing off). Residue runs whose config has no
# dataset featuriser (the PFresGO-recipe CrossAttnFusion runs, trained before the loader-side featuriser was saved)
# get it passed explicitly. enforce_label_space_match=false: each model predicts in its own label space (GO-query
# models need #241, on this branch). Scores < 0.001 are dropped: the evaluators' lowest threshold with -th_step 0.001
# is 0.001, so this changes no metric.
#
# Ported from outputs/cafa5_nklk/predict_one.sh (main checkout, untracked), which ran from the scoring worktree
# (branch scoring/cafa5-nklk, 903706e) on 2026-11-04 to 11-07; the CrossAttnFusion shared-recipe runs used the same
# procedure from the main checkout at fd86240 (profuse-oup experiments/v7/ca_mr_predict_nklk.sh). Only the
# hard-coded paths became environment variables; the GPU is chosen with CUDA_VISIBLE_DEVICES.
set -euo pipefail
if [[ $# -lt 4 ]]; then sed -n '2,11p' "$0"; exit 2; fi
FAMILY=$1; MODEL_DIR=$(realpath "$2"); ASPECT=$3; OUT_CSV=$(realpath -m "$4"); shift 4
D=$(realpath -m "${NKLK:-cafa5_nklk}")
DS=$D/dataset
GO_OBO=$(realpath "${OBO:-data/benchmarks/cafa5/go-basic.obo}")
PY=${PYTHON:-python}
case $FAMILY in residue|sequence|protein) ;; *) echo "unknown FAMILY $FAMILY" >&2; exit 2 ;; esac
case $ASPECT in BPO|CCO|MFO) ;; *) echo "unknown ASPECT $ASPECT" >&2; exit 2 ;; esac
export HYDRA_FULL_ERROR=1 WANDB_MODE=${WANDB_MODE:-disabled}

copy=$D/infer_runs/$(basename "$(dirname "$MODEL_DIR")")_$(basename "$MODEL_DIR")
mkdir -p "$copy/checkpoints"
ln -sf "$MODEL_DIR/checkpoints/best_model.ckpt" "$copy/checkpoints/best_model.ckpt"
for f in go_terms_to_ids.json checkpoints/go_terms_to_ids.json; do
  if [[ -f $MODEL_DIR/$f ]]; then cp "$MODEL_DIR/$f" "$copy/$f"; fi
done
has_dataset_featuriser=$("$PY" - "$MODEL_DIR/checkpoints/config.yaml" "$copy/checkpoints/config.yaml" "$D/store" <<'PY'
import sys
from omegaconf import OmegaConf
src, dst, store = sys.argv[1:]
cfg = OmegaConf.load(src)
# MeanPoolMLP keeps its precomputed config one level up (model.featuriser.precomputed_cfg)
for key in ("dataset.input_featuriser.cfg.precomputed_cfg", "model.featuriser.cfg.precomputed_cfg",
            "model.featuriser.precomputed_cfg"):
    pc = OmegaConf.select(cfg, key)
    if pc is None:
        continue
    if pc.get("level") == "residue":
        pc.cache_dir = f"{store}/residue-memmap"
    elif pc.get("level") == "protein":
        pc.manifest_path, pc.cache_dir, pc.local_dir = (f"{store}/residuemean/manifest.json",
                                                         f"{store}/residuemean", f"{store}/residuemean")
    if "build_if_missing" in pc:
        pc.build_if_missing = False
OmegaConf.save(cfg, dst)
print("yes" if OmegaConf.select(cfg, "dataset.input_featuriser") is not None else "no")
PY
)

feat=()
if [[ $FAMILY == residue ]]; then
  feat=(+inference.dataset.featurize_in_dataloader=true)
  if [[ $has_dataset_featuriser == no ]]; then
    P=+inference.dataset.input_featuriser
    feat+=($P._target_=profuse.features.featurizer.ProteinFeaturizer
           $P.cfg._target_=profuse.features.featurizer.ProteinFeaturizerConfig
           $P.cfg.mode=sequence $P.cfg.trim_residue_to_sequence=true
           $P.cfg.precomputed_cfg._target_=profuse.features.precomputed_config.PrecomputedEmbeddingConfig
           $P.cfg.precomputed_cfg.feature_key=esm1b $P.cfg.precomputed_cfg.level=residue
           $P.cfg.precomputed_cfg.backend=memmap $P.cfg.precomputed_cfg.cache_dir=$D/store/residue-memmap
           $P.cfg.precomputed_cfg.base_name=embeddings $P.cfg.precomputed_cfg.build_if_missing=false)
  fi
fi

mkdir -p "$(dirname "$OUT_CSV")" "$D/hydra"
"$PY" -m profuse.inference \
  inference.model_source=local inference.model_dir=$copy/checkpoints inference.model_filename=best_model.ckpt \
  inference.source=dataset inference.split=test inference.batch_size=32 inference.num_workers=4 \
  inference.enforce_label_space_match=false inference.threshold=0.001 inference.output_csv=$OUT_CSV \
  +inference.dataset.source=$DS +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$GO_OBO \
  +inference.dataset.aspect=$ASPECT +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence \
  hydra.run.dir=$D/hydra/$(basename "$(dirname "$OUT_CSV")")_$ASPECT "${feat[@]}" "$@"
