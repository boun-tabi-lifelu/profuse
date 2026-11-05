# Isolated effect of the intercellular-transport modelling error

The correction removes only 1,529 distributed BPO target pairs with GO:0010496 that are implied by t0-known annotations under the March ontology. Predictions, frozen scoring ontology, IA, known-term exclusions, terms of interest, and max_terms=500 remain unchanged. Fmax is maximized separately on the same 0.001 threshold grid. Empty target proteins drop from the cohort, following the existing evaluation procedure. This measures the effect on the benchmark score; the models themselves are unchanged.

| Model | Original BPO weighted micro Fmax | Only this error removed from targets | Absolute change | All identified BPO artifacts removed |
|---|---:|---:|---:|---:|
| GOAlpha | 0.268649 | 0.394198 | +0.125549 | 0.401103 |
| March ontology-update baseline | 0.552420 | 0.047851 | -0.504568 | 0.000695 |

GOAlpha increases by 46.7% relative to its original BPO score. This single error explains 94.8% of its BPO improvement from the original to the all-artifact-cleaned targets. The ontology-update baseline loses 91.3% of its original BPO score.

CCO/MFO and NK/LK are unchanged by this targeted correction. On the nine-cell mean, GOAlpha therefore moves from approximately 0.52432 to 0.53827, a gain of 0.01395. The mean uses the previously saved four-decimal evaluator cells, so its last digits are approximate. This is not a reranked leaderboard.

If the same erroneous pairs are also excluded from predictions, GOAlpha remains 0.394198 and the baseline becomes 0.048841. Target-only removal is presented in the main table to match the existing report's cleaning procedure. The separate symmetric-mask condition implements pair-specific exclusion from both sides.

These numbers differ from the earlier 0.552420 → 0.031173 graph ablation: that experiment removed the erroneous edges from baseline prediction generation while retaining the erroneous original targets. Here the original predictions are held fixed and the error-derived target pairs are removed.

Validation: official evaluator parsing, identifier handling, fill propagation, and prediction limit are used. A threshold-histogram scorer reproduces the previous official GOAlpha BPO score (0.2686) and all-artifact-cleaned BPO score (0.4011) within their four-decimal saved precision, and the March baseline within 1e-10. Proteins with targets that become entirely known are handled as in the official evaluator, including their eligible predictions. These details matter at the fourth decimal.

Reproduce with the pinned PK evaluator environment:

```bash
python experiments/cafa6_pk_report/score_intercellular_error.py
```

Artifacts: `results/intercellular_error_scores/scores.tsv`, corrected BPO target files, the filtered GOAlpha cohort submission, and `provenance.json`.
