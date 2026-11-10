#!/usr/bin/env bash
# Foldseek baseline on PDBch (unpropagated labels), as in the paper (experiments/paper_reproduction.md, Section 6):
# training chains of the aspect as the database, up to 300 hits, E-value 1e-3, sensitivity 9.5; the terms of each hit are
# weighted by bit score x identity (bitscore_identity, the rule of the BLASTp/DIAMOND/MMseqs2 baselines) or by the
# alignment TM-score (tm_score). Runs on the CPU.
#
# usage: experiments/structgnn_pdbch/run_foldseek.sh <bitscore_identity|tm_score> [MFO BPO CCO] [-- Hydra overrides]
#   e.g. experiments/structgnn_pdbch/run_foldseek.sh tm_score BPO
#        experiments/structgnn_pdbch/run_foldseek.sh bitscore_identity MFO -- --cfg job   # print the config only
# env (repository-relative defaults; run from anywhere inside the repository):
#   PDBCH     PDBch directory with pdb/ (chain structures)   (data/benchmarks_dep/PDBch)
#   FOLDSEEK  Foldseek executable                            (foldseek on PATH; the paper used version 10.941cd33)
#   PY        Python with profuse installed                  (python)
# Writes models/pdbch/<A>/foldseek_<scheme>_pdbch_<a>/ (database, search results) and
# predictions/pdbch/foldseek_<scheme>/predictions_<A>_foldseek.csv.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
PDBCH=${PDBCH:-data/benchmarks_dep/PDBch}
SCHEME=${1:?usage: run_foldseek.sh <bitscore_identity|tm_score> [ASPECT ...] [-- Hydra overrides]}; shift
case $SCHEME in bitscore_identity|tm_score) ;; *) echo "scheme must be bitscore_identity or tm_score" >&2; exit 2 ;; esac
ASPECTS=()
while [[ $# -gt 0 && $1 != -- ]]; do ASPECTS+=("$1"); shift; done
[[ $# -gt 0 ]] && shift                                  # drop "--"
[[ ${#ASPECTS[@]} -gt 0 ]] || ASPECTS=(MFO BPO CCO)
for A in "${ASPECTS[@]}"; do
  EXP=foldseek_${SCHEME}_pdbch_${A,,}; RUN=models/pdbch/$A/$EXP
  "${PY:-python}" -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=$PDBCH \
    dataset.aspect=$A exp_name=$EXP baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 \
    baseline.foldseek_sensitivity=9.5 baseline.foldseek_exe=${FOLDSEEK:-foldseek} baseline.structure_suffix=.pdb \
    baseline.similarity_metric=pident baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json \
    hydra.run.dir=$RUN output_dir=predictions/pdbch/foldseek_$SCHEME "$@"
done
