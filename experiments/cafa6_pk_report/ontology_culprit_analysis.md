# Which GO edits drive the ontology-update baseline?

This analysis holds the distributed PK targets, frozen evaluation graph, IA weights, and known-term exclusions fixed. It changes only the graph used to propagate the distributed t0-known annotations. Scores below are **weighted micro Fmax**, matching the earlier 0.552 / 0.452 / 0.474 baseline comparison. They do not attribute changes in GOAlpha's own performance.

## Controlled edge ablations

For each intervention, remove only direct edges into the named parent that exist in GO 2026-03-25 but not in the frozen graph. Clear cached ancestors, regenerate predictions, and score against the original distributed targets. This isolates the effect of those edges within the baseline pipeline; comparing whole GO releases alone cannot do that.

| Intervention to March propagation graph | Edges removed | Aspect | Full baseline | After intervention |
|---|---:|---|---:|---:|
| New parents into GO:0010496 intercellular transport | 66 | BPO | 0.552420 | 0.031173 |
| New parents into GO:0005576 extracellular region | 4 | CCO | 0.451952 | 0.075023 |
| New parent into GO:0140104 molecular carrier activity | 1 | MFO | 0.473651 | 0.280357 |
| New parent into GO:0140522 fusogenic activity | 1 | MFO | 0.473651 | 0.395700 |
| New parents into GO:0043168 anion binding | 5 | MFO | 0.473651 | 0.449462 |
| All five groups combined | 77 | MFO | 0.473651 | 0.145557 |

The intercellular-transport intervention removes 1,529 recovered target labels, reducing BPO recovered labels from 1,723 to 194. It removes **95.85% of the baseline's recovered BPO true-positive IA**, or **36.70% of all distributed BPO target IA**. The 1,529 labels are only 8.48% of BPO target labels, illustrating how their high IA increases their weight. This is a 0.521246 absolute Fmax decrease. Fmax is nonlinear, so recovered-IA fractions are the cleaner additive attribution measure.

The extracellular-region term is recovered for 1,455 proteins and represents **86.65% of recovered CCO IA**, or **25.30% of total CCO target IA**. In MFO, molecular carrier activity and fusogenic activity account for 48.79% and 20.52% of recovered IA, respectively. Term-level attribution and edge ablation need not match exactly: another path or seed can still imply a term after a particular edge is removed.

The intercellular-transport edits do not affect CCO or MFO scores. The problem is broader than that one group of edits.

## Stability across releases

All rows score the same distributed targets. These are not the counterfactual ground truths in the original report's §7.

| Propagation GO release | BPO | CCO | MFO |
|---|---:|---:|---:|
| 2025-10-10 | 0.000084 | 0.000211 | 0.000000 |
| 2026-01-23 | 0.003629 | 0.076310 | 0.001427 |
| 2026-03-25 | 0.552420 | 0.451952 | 0.473651 |
| 2026-05-19 | 0.543629 | 0.450465 | 0.473154 |
| 2026-06-19 | 0.461869 | 0.450465 | 0.473154 |
| 2026-08-05 | 0.022753 | 0.450465 | 0.472454 |

BPO is highly release-sensitive. CCO and MFO are stable across the four tested releases from March onward. This is persistence in these snapshots, not a guarantee about future releases or biological correctness.

Adding the same 66 March intercellular-transport edges to the August graph restores BPO from **0.022753 to 0.467871**. It does not fully reach March because August contains other changes, including false positives against March-derived targets. Conversely, removing August's GO:0160108 predictions improves BPO only from 0.022753 to 0.027464. Its weighted precision rises from 0.05476 to 0.31418, but weighted recall remains 0.01436: most of the score collapse is lost target recovery after the intercellular edit is reverted, not solely the new false positives.

## Robustness and limits

- **Computation:** The controlled scorer reproduces all nine prior full-precision January/March/August results within 1e-10, and agrees with the pinned PK evaluator at its saved precision. Edge lists and input hashes are preserved.
- **Seeds:** Repeating all releases with only the most specific known terms under the frozen graph changes March BPO from 0.552420 to 0.553303, leaves CCO unchanged, and changes MFO from 0.473651 to 0.471437. This supports the conclusion that redundant inherited seed annotations do not explain the large effect. These reduced seeds are not guaranteed to equal raw direct annotations.
- **Biological validity:** The graph files establish that the relationships were present and later absent. They do not establish the curators' reason for reverting them. Persistent CCO/MFO edits may reflect legitimate ontology improvements, yet still enter a mixed-graph PK difference without new protein-level annotations.
- **Scope:** Results cover the distributed PK cohort and annotation snapshots. Raw direct annotations, full target populations, and annotation retractions would be needed for a complete reconstruction. No confidence intervals or claim of robustness across taxa or independent cohorts is made.
- **Interpretation:** The baseline is a reliable diagnostic of graph-derived recoverability. Its score is not a reliable measure of predicting new protein-level knowledge, and the magnitude is not stable across GO releases, especially in BPO. Quantifying the effects on GOAlpha or leaderboard rankings requires rescoring those submissions under controlled target definitions.

The 1,529 BPO proteins above are proteins for which GO:0010496 is recovered, not necessarily proteins whose only evaluated target is that term. Under the evaluator's frozen propagation and known exclusions, 1,473 have GO:0010496 as their sole remaining BPO target.

Reproduce from the repository root:

```bash
python3 experiments/cafa6_pk_report/analyze_ontology_culprits.py
```

Outputs in `results/ontology_culprits/`: `edge_ablations.tsv`, `ablated_edges.tsv`, `release_sensitivity.tsv`, `top_recovered_terms.tsv`, and `provenance.json`.
