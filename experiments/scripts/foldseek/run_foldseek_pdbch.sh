#!/usr/bin/env bash

# Foldseek baseline on PDBch with the settings of the paper
# (experiments/paper_reproduction.md, Alignment baselines; guide: experiments/pdbch.md):
# the training chains of the aspect as the database, up to 300 hits, E-value
# 1e-3, sensitivity 9.5; the terms of each hit are weighted by bit score x
# identity (bitscore_identity, the rule of the BLASTp/DIAMOND/MMseqs2
# baselines) or by the alignment TM-score (tm_score). PDBch labels are not
# propagated (PDBCH_DIR has no go-basic.obo). Runs on the CPU. Score the
# predictions as in experiments/paper_reproduction.md, Evaluation (PDBch).
#
#   bash experiments/scripts/foldseek/run_foldseek_pdbch.sh <bitscore_identity|tm_score> [ASPECT ...] [-- Hydra overrides]
#   bash experiments/scripts/foldseek/run_foldseek_pdbch.sh tm_score BPO
#   bash experiments/scripts/foldseek/run_foldseek_pdbch.sh bitscore_identity MFO -- --cfg job   # print the config only
#   DRY_RUN=1 bash experiments/scripts/foldseek/run_foldseek_pdbch.sh tm_score                   # print the commands only
#
# Aspects: the arguments after the scheme, else ASPECTS, else "MFO BPO CCO".
# Environment: PDBCH_DIR (default data/benchmarks/pdbch, with the chain
# structures in pdb/); FOLDSEEK (default foldseek on PATH; the paper used
# Foldseek 10.941cd33); PYTHON_BIN (default python); DRY_RUN=1.
# Writes models/pdbch/<ASPECT>/foldseek_<scheme>_pdbch_<aspect>/ (database,
# staged structures, search results) and
# predictions/pdbch/foldseek_<scheme>/predictions_<ASPECT>_foldseek.csv.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

usage() {
  echo "Usage: $0 <bitscore_identity|tm_score> [ASPECT ...] [-- Hydra overrides]" >&2
}

SCHEME="${1:-}"
case "${SCHEME}" in
  bitscore_identity|tm_score) shift ;;
  -h|--help) usage; exit 0 ;;
  *) usage; exit 1 ;;
esac

aspects=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  case "$1" in
    MFO|BPO|CCO) aspects+=("$1"); shift ;;
    *) die "aspect must be MFO, BPO or CCO; got: $1" ;;
  esac
done
[[ $# -gt 0 ]] && shift   # drop "--"
if [[ ${#aspects[@]} -eq 0 ]]; then
  read -r -a aspects <<< "${ASPECTS:-MFO BPO CCO}"
fi

PYTHON_BIN="$(resolve_python_cmd)"
PDBCH_DIR="${PDBCH_DIR:-data/benchmarks/pdbch}"
FOLDSEEK="${FOLDSEEK:-foldseek}"
ensure_repo_root

for aspect in "${aspects[@]}"; do
  aspect_dir="$(aspect_to_dir "${aspect}")"
  exp_name="foldseek_${SCHEME}_pdbch_${aspect_dir}"
  run_dir="models/pdbch/${aspect}/${exp_name}"
  log "Foldseek ${SCHEME} ${aspect} -> ${run_dir}"
  run_cmd "${PYTHON_BIN}" -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb \
    "dataset.source=${PDBCH_DIR}" "dataset.aspect=${aspect}" "exp_name=${exp_name}" \
    "baseline.scoring_scheme=${SCHEME}" baseline.k=300 baseline.e_value=1e-3 baseline.foldseek_sensitivity=9.5 \
    "baseline.foldseek_exe=${FOLDSEEK}" baseline.structure_suffix=.pdb baseline.similarity_metric=pident \
    "baseline.work_dir=${run_dir}" "dataset.label_map_path=${run_dir}/label_map_${aspect}.json" \
    "hydra.run.dir=${run_dir}" "output_dir=predictions/pdbch/foldseek_${SCHEME}" "$@"
done
