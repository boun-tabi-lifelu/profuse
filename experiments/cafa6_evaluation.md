# CAFA6 final evaluation (May 2026 ground truth)

CAFA6 ran on Kaggle from 2025-10-15 (launch) to 2026-02-02 (submission
deadline), with the final evaluation on 2026-06-01. The organizers published
the ground truth on figshare
([DOI 10.6084/m9.figshare.32861969](https://figshare.com/articles/dataset/CAFA6_Kaggle_Evaluation_Data/32861969)).

The `cafa6` benchmark holds the Kaggle training set and this ground truth in
the standard split layout, with the NK/LK/PK settings as test subsets. The
[CAFA6 tutorial](../docs/source/tutorials/cafa6_dataset_creation.md) covers
the data sources and release versions, building the benchmark with
`experiments/scripts/prepare_cafa6.py`, scoring, and the `profuse-cafa6`
temporal benchmark.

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
