#!/usr/bin/env bash

# Common split/aspect constants for experiment scripts.
# shellcheck shell=bash

# Aspects the split runners loop over, in this order. ASPECTS in the
# environment (e.g. "BPO" or "MFO CCO") selects a subset.
read -r -a ASPECTS <<< "${ASPECTS:-MFO BPO CCO}"
for _aspect in "${ASPECTS[@]}"; do
  case "${_aspect}" in
    MFO|BPO|CCO) ;;
    *) printf 'ERROR: ASPECTS must list MFO, BPO or CCO; got: %s\n' "${_aspect}" >&2; exit 1 ;;
  esac
done
unset _aspect
