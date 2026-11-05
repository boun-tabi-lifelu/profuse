# Ontology-update baseline at the CAFA6 submission deadline

This experiment freezes the distributed `May2026_groundtruth_PK_known.tsv` annotations and re-propagates them with GO 2026-01-23, the latest archived release dated before the February 2, 2026 final submission deadline. It scores the resulting terms against the **actual distributed PK ground truth**, with the frozen evaluation ontology, official information accretion, terms of interest, and known-term exclusions.

For each protein and aspect, predictions are `(closure_GO_2026-01-23(known) ∩ official_TOI) − known`, each with confidence 1.0. No new protein annotations are added. Seeds are the already propagated distributed known annotations, rather than raw direct t0 annotations. This is a retrospective benchmark control using the distributed PK cohort; a complete prospective submission would require the annotations and target population actually available at the deadline. An archive release date alone does not establish its original publication timestamp.

The January ontology produces **309 predictions across 130 protein–aspect pairs**: 116 BPO predictions, 191 CCO predictions, and 2 MFO predictions. After frozen evaluation-graph propagation, these recover **254 of 31,051 distributed PK labels (0.818%)**: 61 BPO, 191 CCO, and 2 MFO. Forty-eight protein–aspect targets are fully recoverable: 9 BPO, 38 CCO, and 1 MFO. Counts cover only proteins in the distributed PK-known file.

The report's existing §7 January scores refer to a **counterfactual reconstructed ground truth**, so they do not answer how a January baseline performs against the actual distributed benchmark. This experiment retains the distributed benchmark as the target. The March release is evaluated with the same script as an oracle comparison. The cleaned target subtracts terms implied by the known set under GO 2026-03-25, matching the report's artifact-removal rule.

Because every prediction has confidence 1.0, all thresholds strictly between 0 and 1 produce identical results. The runner uses `-th_step 0.5` (threshold 0.5 only), which gives exactly the same Fmax as the full 0.001 grid for these binary predictions. Pass `--threshold-step 0.001` to run the full grid. All other evaluator settings match the report.

Reproduce from the repository root (PK-aware evaluator pinned to `e386b08`):

```bash
python experiments/cafa6_pk_report/score_ontology_update.py --cafaeval /path/to/cafaeval
python experiments/cafa6_pk_report/score_ontology_update.py --release 2026-03-25 --cafaeval /path/to/cafaeval
```

Outputs are under `results/ontology_update_<release>/`: prediction TSV, coverage counts, macro scores (`scores.tsv`), weighted micro scores (`weighted_micro_scores.tsv`), full evaluator outputs, cleaned target, and input hashes (`provenance.json`). Macro Fmax and weighted micro Fmax are distinct metrics; compare like with like. The weighted micro score is the metric used in the report's GOAlpha table.

## Scores on the distributed PK benchmark

| Baseline GO release | BPO weighted micro Fmax | CCO | MFO |
|---|---:|---:|---:|
| 2026-01-23, dated before final deadline | 0.003629 | 0.076310 | 0.001427 |
| 2026-03-25, oracle comparison | 0.552420 | 0.451952 | 0.473651 |
| 2026-08-05, latest archived release checked 2026-10-12 | 0.022753 | 0.450465 | 0.472454 |

These are full-precision set-based cross-checks of the official evaluator's weighted micro calculation: `2 × TP_IA / (prediction_IA + GT_IA)`, after frozen propagation, terms-of-interest filtering, and known-term exclusion. The March values reproduce the earlier 0.552 / 0.452 / 0.474 result. Full-precision values and IA totals are saved in `weighted_micro_crosscheck.tsv`. The evaluator rounds saved values based on threshold spacing (two decimal places with `-th_step 0.5`); `weighted_micro_scores.tsv` retains those official rounded values. The runner checks agreement to that precision.

Thus ontology evolution already present in the January release provides only small gains against the distributed PK benchmark. The strong March control depends mainly on ontology changes after the final submission deadline. This does not diminish its use as a diagnostic of how the distributed target was constructed.

## Latest archived release: 2026-08-05

The [GO release archive](https://release.geneontology.org/) lists 2026-08-05 as its latest release when checked on October 12, 2026. Its `go-basic.obo` header gives `data-version: releases/2026-07-26`; the archive directory and internal ontology date differ. This comparison uses the cached file from the 2026-08-05 directory.

On the same distributed PK benchmark, the baseline produces **3,789 predictions across 2,798 protein–aspect pairs (2,768 unique proteins)** and recovers **2,761 distributed labels** after frozen evaluation propagation: 154 BPO, 1,643 CCO, and 964 MFO. BPO weighted micro Fmax falls to 0.022753, while CCO (0.450465) and MFO (0.472454) remain close to the March baseline.

The reverted GO:0010496 relationships eliminate the large March BPO gain. Other later graph changes produce predictions that are absent from the March-derived distributed targets: GO:0160108 is predicted for 482 proteins and appears in none of their distributed PK targets. CCO retains GO:0005576 for 1,456 proteins, including 1,455 distributed targets. Thus this is a test of the latest graph against the existing benchmark, not a reconstruction of PK ground truth under the latest graph; the §7 counterfactual scores address a different question.

```bash
python experiments/cafa6_pk_report/score_ontology_update.py --release 2026-08-05 --cafaeval /path/to/cafaeval
```

Outputs: `results/ontology_update_2026-08-05/`.
