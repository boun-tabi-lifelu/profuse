#!/bin/bash
# eval_cafa3.sh
#
# Evaluate *all* CAFA3 prediction CSVs under:
#   $PROFUSE_DIR/predictions/cafa3/**/predictions_*.csv
#
# For each file, runs:
#   profuse benchmark run cafa3 <pred_csv> --n-cpu ... --go-obo ... --term-filters ... --save-dir ...
#
# Save-dir convention:
#   $PROFUSE_DIR/results/cafa3/<same-subdir-as-under-predictions>/[mfo|bpo|cco]/
#
# Example:
#   predictions/cafa3/deepgoplus_diamond_ensemble_s50/predictions_MFO_foo.csv
#   -> results/cafa3/deepgoplus_diamond_ensemble_s50/mfo/
#
# Environment: PROFUSE_DIR (default: the repository root), PROFUSE_DATA_DIR
# (default: $PROFUSE_DIR/data), GO_OBO, NCPU, TERM_FILTERS, RESULT_SUBDIR,
# DRY_RUN=1, OVERWRITE=1.

set -euo pipefail

########################
# Config (defaults)
########################
PROFUSE_DIR="${PROFUSE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
NCPU="${NCPU:-8}"

# IMPORTANT: use straight quotes (") not smart quotes
TERM_FILTERS="${TERM_FILTERS:-ic:0-5;ic:5-10;ic:10-max;depth:0-3;depth:4-7;depth:8-max}"

# If PROFUSE_DATA_DIR is not set, use the data directory of the repository
: "${PROFUSE_DATA_DIR:=$PROFUSE_DIR/data}"

GO_OBO="${GO_OBO:-$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo}"

DRY_RUN="${DRY_RUN:-0}"     # set to 1 for dry-run
OVERWRITE="${OVERWRITE:-0}" # set to 1 to re-run even if save-dir exists

# optional subdirectory under the existing aspect dir
# Example values: bins, bins_icdepth, term_filters_v1
RESULT_SUBDIR="${RESULT_SUBDIR:-}"

########################
# Helpers
########################
log() { echo "[$(date +'%F %T')] $*"; }

die() {
  echo "ERROR: $*" >&2
  exit 1
}

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN: $*"
  else
    eval "$@"
  fi
}

########################
# Main
########################
cd "$PROFUSE_DIR"

[[ -d "$PROFUSE_DIR/predictions/cafa3" ]] || die "Missing: $PROFUSE_DIR/predictions/cafa3"
[[ -f "$GO_OBO" ]] || die "GO OBO not found at: $GO_OBO (set GO_OBO or PROFUSE_DATA_DIR)"

log "PROFUSE_DIR      = $PROFUSE_DIR"
log "PROFUSE_DATA_DIR = $PROFUSE_DATA_DIR"
log "GO_OBO           = $GO_OBO"
log "NCPU             = $NCPU"
log "TERM_FILTERS     = $TERM_FILTERS"
log "DRY_RUN          = $DRY_RUN"
log "OVERWRITE        = $OVERWRITE"
echo

# Find all prediction CSVs
mapfile -t PRED_FILES < <(find "$PROFUSE_DIR/predictions/cafa3" -type f -name "predictions_*.csv" | sort)

if [[ "${#PRED_FILES[@]}" -eq 0 ]]; then
  die "No prediction files found under $PROFUSE_DIR/predictions/cafa3 (pattern: predictions_*.csv)"
fi

log "Found ${#PRED_FILES[@]} prediction files."
echo

FAILS=0
SKIPS=0
RUNS=0

for pred in "${PRED_FILES[@]}"; do
  base="$(basename "$pred")"

  # Extract aspect from filename: predictions_<ASPECT>_...
  # Expected aspects: MFO, BPO, CCO
  aspect="$(echo "$base" | sed -nE 's/^predictions_([A-Z]{3})_.*/\1/p')"
  if [[ -z "$aspect" ]]; then
    log "SKIP (cannot parse aspect): $pred"
    ((SKIPS++)) || true
    continue
  fi

  case "$aspect" in
    MFO) aspect_dir="mfo" ;;
    BPO) aspect_dir="bpo" ;;
    CCO) aspect_dir="cco" ;;
    *)
      log "SKIP (unknown aspect '$aspect'): $pred"
      ((SKIPS++)) || true
      continue
      ;;
  esac

  # Relative subdir under predictions/cafa3
  # e.g. predictions/cafa3/deepgoplus_s50 -> deepgoplus_s50
  pred_parent="$(dirname "$pred")"
  rel_subdir="${pred_parent#"$PROFUSE_DIR/predictions/cafa3/"}"
  if [[ "$rel_subdir" == "$pred_parent" ]]; then
    # fallback if prefix stripping failed
    rel_subdir="$(basename "$pred_parent")"
  fi

  if [[ -n "$RESULT_SUBDIR" ]]; then
    save_dir="$PROFUSE_DIR/results/cafa3/$rel_subdir/$aspect_dir/$RESULT_SUBDIR/"
  else
    save_dir="$PROFUSE_DIR/results/cafa3/$rel_subdir/$aspect_dir/"
  fi

  # Skip if already evaluated (unless overwrite)
    if [[ "$OVERWRITE" != "1" && -d "$save_dir" ]]; then
      # Heuristic: if directory exists and contains something, assume done
      if ls -1 "$save_dir" >/dev/null 2>&1; then
        log "SKIP (exists): $save_dir"
        ((SKIPS++)) || true
        continue
      fi
    fi

  run_cmd "mkdir -p \"${save_dir}\""

  log "RUN: $pred"
  log " -> save_dir: $save_dir"

  cmd="profuse benchmark run cafa3 \
\"$pred\" \
--n-cpu \"$NCPU\" \
--go-obo \"$GO_OBO\" \
--term-filters \"$TERM_FILTERS\" \
--save-dir \"$save_dir\""

  if run_cmd "$cmd"; then
    ((RUNS++)) || true
    log "OK: $pred"
  else
    ((FAILS++)) || true
    log "FAIL: $pred"
  fi

  echo
done

log "Done."
log "Runs : $RUNS"
log "Skips: $SKIPS"
log "Fails: $FAILS"

if [[ "$FAILS" -ne 0 ]]; then
  exit 2
fi
