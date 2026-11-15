# CAFA6 final evaluation (May 2026 ground truth)

CAFA6 ran on Kaggle from 2025-10-15 (launch) to 2026-02-02 (submission
deadline, **t0**), with the final evaluation on 2026-06-01. The Kaggle release
(`cafa6` benchmark) contains only training data and an unannotated test
superset. The organizers published the scoring data separately on figshare:

- [CAFA6/Kaggle Evaluation Data](https://figshare.com/articles/dataset/CAFA6_Kaggle_Evaluation_Data/32861969),
  DOI `10.6084/m9.figshare.32861969`, CC BY 4.0
- Ground-truth construction code: <https://github.com/anphan0828/democafa_package>
- [Kaggle leaderboard](https://www.kaggle.com/competitions/cafa-6-protein-function-prediction/leaderboard)

## What gets downloaded

`profuse download-dataset --benchmark cafa6` (or any command that auto-downloads
the `cafa6` benchmark) fetches the Kaggle zip and then the figshare files. Each
figshare file is checked against its published MD5. The layout matches the
CAFA3 release:

```
data/benchmarks/cafa6/
  Train/                      Kaggle training data
  go-basic.obo, IA.tsv        Kaggle files
  Test/
    testsuperset.fasta        Kaggle test superset
    test_terms.tsv            NK + LK + PK ground truth (union, deduplicated)
    groundtruth/              raw figshare files
```

| File in `Test/groundtruth/` | Role |
| --- | --- |
| `May2026_groundtruth_NK.tsv` | new annotations, **No Knowledge** proteins (no experimental terms in any aspect at t0) |
| `May2026_groundtruth_LK.tsv` | new annotations, **Limited Knowledge** proteins (no terms in this aspect, some in others) |
| `May2026_groundtruth_PK.tsv` | new annotations, **Partial Knowledge** proteins (already had terms in this aspect) |
| `May2026_groundtruth_PK_known.tsv` | annotations public at t0 |
| `May2026_groundtruth_terms_of_interest.txt` | terms present in both the frozen and the t1 graph |
| `go-basic.obo`, `IA.tsv` | the organizers' scoring graph (release 2025-06-01) and IA weights |
| `test_sequences.fasta` | 224,121 test proteins whose sequence did not change by t1 |
| `README.md` | the organizers' description |

The ground truth covers 8,023 proteins and 46,205 annotations: NK 749
(MFO 578, BPO 155, CCO 112), LK 485 (MFO 193, BPO 198, CCO 138), PK 6,951
(MFO 1,837, BPO 3,046, CCO 2,716). New annotations are GOA changes between the
2025-12-04 GOA / 2026_01 Swiss-Prot release (t0) and the 2026-04-30 GOA
release (t1). UniProtKB-SubCell and RHEA annotations are excluded.

## Loading and scoring

CAFA6 works the same as CAFA3 and CAFA5: `load_cafa6` (and `dataset=cafa6`)
reads `Test/test_terms.tsv` as the test split, and `profuse benchmark run cafa6`
scores against it with the bundled `go-basic.obo` and `IA.tsv`.

```python
from profuse.data.io import load_cafa6

ds = load_cafa6("data/benchmarks/cafa6")                               # annotated test targets
ds_inf = load_cafa6("data/benchmarks/cafa6", test_targets="superset")  # full superset for inference
```

```bash
profuse benchmark run cafa6 predictions.tsv --save-dir results/cafa6
```

PK proteins also appear in `Train/` with their pre-deadline annotations. The
test copy is stored under a `_1` key, as for other CAFA versions.

Before this change, the loader looked only for `Test (Targets)/`, so the CAFA6
`Test/` superset was never attached.

### Differences from the official scores

`benchmark run cafa6` scores the union of all settings the same way as CAFA3 and
CAFA5. The organizers' call scores each setting separately and adds filters:

```bash
cafaeval go-basic.obo predictions/ May2026_groundtruth_PK.tsv -ia IA.tsv \
  -known May2026_groundtruth_PK_known.tsv -no_orphans -norm cafa -prop fill \
  -toi May2026_groundtruth_terms_of_interest.txt -max_terms 500 -th_step 0.001
```

- **Known terms.** For PK proteins, the organizers ignore terms the protein
  already had at t0 (`-known`). Our evaluator has no such filter, so predicting a
  term that was already known counts as a false positive. On the real PK files,
  perfect predictions plus every known term score weighted F-max
  0.64 / 0.49 / 0.55 (MFO/BPO/CCO) here and 1.0 with the filter.
- **Terms of interest.** Only terms in `May2026_groundtruth_terms_of_interest.txt`
  are scored officially (`-toi`).
- **IA and GO graph.** The Kaggle `IA.tsv` differs from the figshare one. Pass
  `--go-obo Test/groundtruth/go-basic.obo --ia-file Test/groundtruth/IA.tsv` to
  use the organizers' files.

The installed `cafaeval` 1.3.0 has no `-known`/`-toi`; reproducing the official
numbers needs a cafaeval release that supports them.

## Kaggle metric and leaderboard

Kaggle scores each aspect with weighted F-max (IA weights, "full" evaluation
mode of Jiang et al., Genome Biol 2016) and reports the arithmetic mean over
MF, BP and CC. The final private leaderboard uses roughly 50% of the test data,
so a local score on the full ground truth is close to, but not the same as, a
leaderboard score.

Final private leaderboard, top 10 (2,177 teams):

| Rank | Team | Score |
| ---: | --- | ---: |
| 1 | GOAlpha | 0.52430 |
| 2 | protein_team | 0.48731 |
| 3 | yuanllo153 | 0.44640 |
| 4 | FrOzen777 | 0.43883 |
| 5 | AyPy | 0.43468 |
| 6 | Stefan Stefanov | 0.43424 |
| 7 | alan chen + john hsu | 0.42902 |
| 8 | Xiong Peng | 0.42796 |
| 9 | evansrita | 0.42688 |
| 10 | Bowen Jin | 0.42531 |

Rank 50 scores about 0.392.
