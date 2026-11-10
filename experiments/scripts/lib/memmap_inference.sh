#!/usr/bin/env bash
# Inference overrides that read ESM-1b residue embeddings from a memmap store
# (embeddings.npy + embeddings_index.json) in the dataloader workers. Shared by
# the run_*_cafa5_memmap.sh runners.
# shellcheck shell=bash

# memmap_inference_overrides STORE [OFFSET_SAMPLER]
#   Sets the array MEMMAP_INFERENCE_OVERRIDES to the +inference.dataset.*
#   overrides for the memmap store STORE. OFFSET_SAMPLER=1 (default) also
#   orders the proteins by their offset in the store and drops proteins that
#   are not in it; 0 leaves the dataset order.
memmap_inference_overrides() {
  local store="$1"
  local offset_sampler="${2:-1}"
  MEMMAP_INFERENCE_OVERRIDES=()
  if [[ "${offset_sampler}" == "1" ]]; then
    MEMMAP_INFERENCE_OVERRIDES+=(
      "+inference.dataset.offset_sampler_index_path=${store}/embeddings_index.json"
      +inference.dataset.offset_sampler_drop_missing=true
    )
  fi
  MEMMAP_INFERENCE_OVERRIDES+=(
    +inference.dataset.pin_memory=true
    +inference.dataset.featurize_in_dataloader=true
    +inference.dataset.input_featuriser._target_=profuse.features.featurizer.ProteinFeaturizer
    +inference.dataset.input_featuriser.cfg._target_=profuse.features.featurizer.ProteinFeaturizerConfig
    +inference.dataset.input_featuriser.cfg.mode=sequence
    +inference.dataset.input_featuriser.cfg.trim_residue_to_sequence=true
    +inference.dataset.input_featuriser.cfg.precomputed_cfg._target_=profuse.features.precomputed_config.PrecomputedEmbeddingConfig
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.feature_key=esm1b
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.level=residue
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.backend=memmap
    "+inference.dataset.input_featuriser.cfg.precomputed_cfg.cache_dir=${store}"
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.base_name=embeddings
    +inference.dataset.input_featuriser.cfg.precomputed_cfg.build_if_missing=false
  )
}
