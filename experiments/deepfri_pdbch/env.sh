# Shared paths for the DeepFRI PDBch experiment scripts (sourced). Every variable can be overridden from the environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${PROFUSE_ROOT:-$(git -C "$HERE" rev-parse --show-toplevel)}
OUT=${DEEPFRI_OUT:-$ROOT/outputs/deepfri_pdbch_seeds}       # logs, scoring inputs, scores
PY=${PY:-python}
# PDBch with the graph cache (graphs/) and no go-basic.obo beside it, so the loader does not propagate labels.
PDBCH_DIR=${PDBCH_DIR:-$ROOT/data/benchmarks_dep/PDBch}
# ESM-1b residue memmap with a uid-keyed index (build_memmap.py + remap_memmap_index.py). A copy on local disk is faster.
ESM_MEMMAP=${ESM_MEMMAP:-data/embeddings/pdb_esm1b/memmap}
FOLDSEEK=${FOLDSEEK:-foldseek}
export PROFUSE_DATA_DIR=${PROFUSE_DATA_DIR:-$ROOT/data}
mkdir -p "$OUT/logs"
