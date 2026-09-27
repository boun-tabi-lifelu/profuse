#!/usr/bin/env bash
# DeepGOPlus (DiamondScore + CNN, alpha-weighted) through the profuse ensemble.
#
#   E0  DeepGOPlus replication: released DIAMOND hits + released DeepGOCNN predictions
#   E1  as E0, DIAMOND re-run with profuse DiamondBaseline (DIAMOND 2.1.11, DeepGOPlus settings)
#   E2  DiamondScore on profuse labels (is_a+part_of) + ProteinCNN M4r (min50)
#   E3  DiamondScore on profuse labels + DeepGOCNN C1 (their code, min50 labels)
#   D*  DIAMOND member alone (alpha = 1)
#
# alpha = DeepGOPlus' published values (MFO 0.55, BPO 0.59, CCO 0.46), not tuned on test.
# Every output is scored with the DeepGOPlus 2019 evaluator (GT dgp, unrestricted) and
# `profuse benchmark run` (default / dgp_like settings; GT unrestricted).
set -euo pipefail

ROOT=/cta/users/guludogan/profuse
X=$ROOT/experiments/deepgocnn_comparison
C=$ROOT/outputs/deepgocnn_comparison
O=$C/deepgoplus_ensemble
D=$ROOT/data/external/deepgoplus
U=$C/data_unrestricted_dgpfmt
PYP=~/miniconda3/envs/profuse/bin/python   # profuse env
PYD=~/venvs/deepgoplus-tf/bin/python       # DeepGOPlus env (evaluator imports their utils.py)
PROFUSE=~/miniconda3/envs/profuse/bin/profuse
GO_OBO=$ROOT/data/benchmarks/cafa3/go.obo
IA=$ROOT/data/benchmarks/cafa3/IA_computed.txt
export PATH=~/miniconda3/envs/profuse/bin:$PATH
cd "$X"
mkdir -p "$O/members" "$O/logs"

M=$O/members

# ---------------------------------------------------------------- members
[ -f "$M/cnn_A0_released.csv" ] || $PYP deepgoplus_ensemble.py cnn-member \
  --preds-pkl $D/predictions.pkl --terms-pkl $D/terms.pkl --out-csv $M/cnn_A0_released.csv
[ -f "$M/diamond_dgplabels_released.csv" ] || $PYP deepgoplus_ensemble.py diamond-member \
  --train-pkl $D/train_data.pkl --test-pkl $D/test_data.pkl --hits released \
  --released-hits-file $D/test_diamond.res --work-dir $O/diamond_work_dgplabels_released \
  --out-csv $M/diamond_dgplabels_released.csv
[ -f "$M/diamond_dgplabels_live.csv" ] || $PYP deepgoplus_ensemble.py diamond-member \
  --train-pkl $D/train_data.pkl --test-pkl $D/test_data.pkl --hits live \
  --work-dir $O/diamond_work_dgp --out-csv $M/diamond_dgplabels_live.csv
# Same sequences and DIAMOND database; only the template annotations change.
[ -f "$M/diamond_unrestricted_live.csv" ] || $PYP deepgoplus_ensemble.py diamond-member \
  --train-pkl $U/train_data.pkl --test-pkl $D/test_data.pkl --hits live \
  --work-dir $O/diamond_work_dgp --out-csv $M/diamond_unrestricted_live.csv

# ------------------------------------------------------------ combination
# One pass per run covers all aspects: each term gets its own aspect's alpha (go.obo),
# as in DeepGOPlus. combined.csv (all namespaces) feeds the DeepGOPlus evaluator; the
# per-aspect split (namespace terms minus root) feeds `profuse benchmark run`.
combine() {  # name diamond_csv cnn_csv...
  local name=$1 dia=$2; shift 2
  local out=$O/$name/combined.csv cnn_args=()
  for c in "$@"; do cnn_args+=(--cnn-csv "$c"); done
  [ -f "$O/$name/csv/predictions_CCO.csv" ] && [ -f "$out" ] && return 0
  {
    [ -f "$out" ] || $PYP deepgoplus_ensemble.py combine --diamond-csv "$dia" "${cnn_args[@]}" \
      --test-pkl $D/test_data.pkl --go-obo $GO_OBO --out-csv "$out"
    $PYP deepgoplus_ensemble.py split-aspects --csv "$out" --go-obo $GO_OBO \
      --out-prefix $O/$name/csv/predictions
  } > $O/logs/combine_${name}.log 2>&1
}
per_aspect() { for a in MFO BPO CCO; do echo "${1//\{A\}/$a}"; done; }
combine E0_dgp_released_hits $M/diamond_dgplabels_released.csv $M/cnn_A0_released.csv
combine E1_dgp_diamond_rerun $M/diamond_dgplabels_live.csv $M/cnn_A0_released.csv
combine E2_unrestricted_diamond_M4r $M/diamond_unrestricted_live.csv \
  $(per_aspect "$C/M4r_proteincnn_rerun_min50/csv/predictions_{A}.csv")
combine E3_unrestricted_diamond_C1 $M/diamond_unrestricted_live.csv \
  $(per_aspect "$C/eval/C1_deepgocnn_profusedata/csv/predictions_{A}.csv")

# DIAMOND alone: the member CSV is its own "combined" output (alpha = 1).
for pair in D0_diamondscore_dgplabels_released:diamond_dgplabels_released \
            D1_diamondscore_dgplabels_rerun:diamond_dgplabels_live \
            D2_diamondscore_unrestricted:diamond_unrestricted_live; do
  name=${pair%%:*}; src=$M/${pair##*:}.csv
  mkdir -p $O/$name; ln -sf "$src" $O/$name/combined.csv
  [ -f $O/$name/csv/predictions_CCO.csv ] || $PYP deepgoplus_ensemble.py split-aspects \
    --csv "$src" --go-obo $GO_OBO --out-prefix $O/$name/csv/predictions
done

# ------------------------------------------------------------- evaluation
eval_jobs() {
  for name in E0_dgp_released_hits E1_dgp_diamond_rerun E2_unrestricted_diamond_M4r \
              E3_unrestricted_diamond_C1 D0_diamondscore_dgplabels_released \
              D1_diamondscore_dgplabels_rerun D2_diamondscore_unrestricted; do
    for a in MFO BPO CCO; do
      # The cells the Stage 5 table shows: paper protocol, DeepGOPlus evaluator on the
      # unrestricted GT, and the profuse evaluator (both settings) on the unrestricted GT.
      echo "dgp $name $a dgp"
      echo "dgp $name $a unrestricted"
      for setting in default dgp_like; do echo "profuse $name $a unrestricted $setting"; done
    done
  done
}
ont_of() { case $1 in MFO) echo mf ;; BPO) echo bp ;; CCO) echo cc ;; esac; }
run_eval() {
  local ev=$1 name=$2 a=$3 gt=$4 setting=${5:-}
  if [ "$ev" = dgp ]; then
    local out=$O/$name/dgp_eval/$gt/$a.json
    [ -f "$out" ] && return 0
    local train=$D/train_data.pkl test=$D/test_data.pkl
    [ "$gt" = unrestricted ] && train=$U/train_data.pkl test=$U/test_data.pkl
    mkdir -p "$(dirname "$out")"
    $PYD $X/deepgoplus_eval_2019.py --go-file $GO_OBO --train-data-file $train \
      --test-data-file $test --preds-csv $O/$name/combined.csv --ont $(ont_of $a) \
      --workers 8 --out-json "$out" > "${out%.json}.log" 2>&1
  else
    local save=$O/$name/profuse_eval/$gt/$setting/$a
    [ -f "$save/metrics_best.csv" ] && return 0
    local gtdir=$ROOT/data/benchmarks/cafa3 extra=()
    [ "$gt" = dgp ] && gtdir=$C/data_dgp_profusefmt
    [ "$setting" = dgp_like ] && extra=(--propagate-mode max --th-step 0.01)
    mkdir -p "$save"
    $PROFUSE benchmark run $gtdir $O/$name/csv/predictions_$a.csv --split test \
      --go-obo $GO_OBO --ia-file $IA --n-cpu 4 --save-dir "$save" "${extra[@]}" \
      > "$save/eval.log" 2>&1
  fi
}
export -f run_eval ont_of
export O D U C X ROOT PYD PROFUSE GO_OBO IA
eval_jobs | xargs -P 12 -L 1 bash -c 'run_eval "$@"' _

$PYP $X/deepgoplus_ensemble_report.py --root $O
