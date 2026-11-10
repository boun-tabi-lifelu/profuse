# profuse dataset releases

The dataset archives behind the paper, in the profuse benchmark layout. This page collects the dataset cards that were
kept next to the archives (`data/releases_final/README.md`, `data/releases_unrestricted/README.md`,
`data/releases_cut/README.md`) with repository-relative paths. The commands that build them are in
[README.md, Section 2 (Data releases)](README.md#data-releases); all paths below are relative to the repository root.

| Directory | Releases | Built by | Used in the paper guide for |
|---|---|---|---|
| `data/releases/` | earlier `profuse-cafa3-L-min10`, `-L-min50` (test cut to the training label space) | `scripts/export_split_dataset.py` + `scripts/package_split_dataset.py` | input of the unrestricted CAFA3 min10/min50 releases |
| `data/releases_unrestricted/` | 11 label-variant releases, full test sets | `scripts/build_label_variant_releases.py --protocol unrestricted` | CAFA3 scoring ground truth and `test.csv`; CAFA3 inference datasets |
| `data/releases_cut/` | 10 label-variant releases, test cut to each label space (the earlier protocol) | `scripts/build_label_variant_releases.py --protocol cut` | not used by the reported scores |
| `data/releases_final/` | 5 final profuse-cafa5 releases, the 6 unrestricted CAFA3 releases, `cafa5-official-nklk` | `scripts/build_13code_releases.py`, `scripts/build_cafa5_official_release.py` | profuse-cafa5 scoring ground truth, `IA.txt`, `test.csv` |

Each directory holds `staging/<name>/` (the release contents), `<name>.zip` and `SHA256SUMS`. The archives were
uploaded to private Hugging Face dataset repositories (`lifelu/profuse-datasets-unrestricted`, `-cut` and `-final`);
the registered benchmark URLs of `profuse/data/benchmarks/builtin.py` still point to the earlier GitHub release.

## Final releases (`data/releases_final/`)

| Archive | Contents | Train | Val | Test |
| --- | --- | ---: | ---: | ---: |
| `profuse-cafa5` | [profuse-cafa5](#profuse-cafa5), all GO terms | 140,737 | 1,563 | 582 |
| `profuse-cafa5-L-min10` | profuse-cafa5, min10 label space | 140,737 | 1,562 | 582 |
| `profuse-cafa5-L-min50` | profuse-cafa5, min50 label space | 140,732 | 1,560 | 582 |
| `profuse-cafa5-L-min10_random_tv` | profuse-cafa5 min10, random 90/10 train/val | 126,663 | 14,074 | 582 |
| `profuse-cafa5-L-min10_seqsim_s30_tv` | profuse-cafa5 min10, 30%-identity 90/10 train/val | 126,673 | 14,064 | 582 |
| `profuse-cafa3-L-min10` | [profuse-cafa3](#profuse-cafa3), min10 label space | 66,840 | – | 3,328 |
| `profuse-cafa3-L-min50` | profuse-cafa3, min50 label space | 66,840 | – | 3,328 |
| `profuse-cafa3-L-min10_random_tv` | profuse-cafa3 min10, random 90/10 train/val | 60,156 | 6,684 | 3,328 |
| `profuse-cafa3-L-min10_seqsim_s30_tv` | profuse-cafa3 min10, 30%-identity 90/10 train/val | 60,150 | 6,690 | 3,328 |
| `profuse-cafa3-L-min50_random_tv` | profuse-cafa3 min50, random 90/10 train/val | 60,156 | 6,684 | 3,328 |
| `profuse-cafa3-L-min50_seqsim_s30_tv` | profuse-cafa3 min50, 30%-identity 90/10 train/val | 60,054 | 6,786 | 3,328 |
| `cafa5-official-nklk` | [official CAFA 5 No-/Limited-knowledge ground truth](#cafa5-official-nklk), test only | – | – | 4,011 |

Counts are proteins with annotations. `min10` / `min50` keep the GO terms with at least 10 / 50 training proteins.
Within each family, every archive ships the same full test set: it is not restricted to the training label space.
The six CAFA3 archives are those of `data/releases_unrestricted/`, byte for byte (same `SHA256SUMS` lines).

### profuse-cafa5

Temporal protein function prediction benchmark built from UniProt-GOA in the style of CAFA 5. The training set is the
GOA 2022-11-17 snapshot. Validation and test hold the annotations proteins gain between GOA 2022-11-17 → 2023-07-12
and 2023-07-12 → 2023-12-04. GO release 2023-01-01; annotations are propagated over `is_a` and `part_of` without the
three root terms.

These archives supersede the earlier profuse-cafa5 releases. Training files, `IA.txt` and the GO files are unchanged.
**Only the validation and test sets differ**, in two ways:

1. **Only each protein's target aspects are evaluated.** The earlier val/test files held a protein's whole newer
   annotation record. That also covered aspects it was already annotated in before the interval, so known
   annotations were scored as new. For example, a limited-knowledge protein was scored in all three aspects, and a
   protein in both val and test repeated its val terms in test. Now a no-knowledge (NK) protein is scored in the
   aspects it gained annotations in, and a limited-knowledge (LK) protein only in its newly annotated aspects.
2. **The CAFA 5 evidence rule.** Annotations with EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC **and the high-throughput
   codes HTP, HDA, HMP, HGI, HEP** count as experimental, both as prior knowledge and as new annotations. This is the
   CAFA 5 rule (De Paolis Kaluza et al. 2026, bioRxiv 10.64898/2026.04.27.716980, Appendix B.2, Table A1), and
   CAFA 6's organizer code uses it too. An aspect that already had high-throughput annotations before the interval is
   therefore not a target. Most of these are CCO localisation-screen annotations.

- **Training label space.** `-L-min10` / `-L-min50` keep GO terms with at least 10 / 50 training proteins.
- **Validation.** The `_tv` releases split the training proteins 90/10, either at random or at 30% sequence identity.
  Their validation sets are unchanged.
- **Test.** All releases share the same full, unrestricted test set.

**Test set (all releases):** 582 proteins and 10,916 annotations. Cells are proteins / annotations.

| | MFO | BPO | CCO | all |
| --- | ---: | ---: | ---: | ---: |
| NK | 104 / 739 | 118 / 2,705 | 103 / 1,082 | 181 / 4,526 |
| LK | 153 / 908 | 182 / 4,293 | 128 / 1,189 | 401 / 6,390 |
| all | 257 / 1,647 | 300 / 6,998 | 231 / 2,271 | 582 / 10,916 |

Validation (`profuse-cafa5`): 1,563 proteins and 23,783 annotations. NK has 447 proteins (MFO 215, BPO 298, CCO 189)
and LK has 1,116 (MFO 597, BPO 351, CCO 294). Per-release counts are in `data/releases_final/stats.json`.

Compared with the earlier test set (606 proteins, 23,758 annotations):

- Restricting to target aspects removes 51.5% of the annotations.
- The 13-code rule then removes 48 protein-aspects whose aspect already had high-throughput annotations (34 of them
  CCO), and 24 proteins with them.
- 56 protein-aspects move from NK to LK, because these proteins had high-throughput annotations in another aspect.
- The 13-code rule also makes 2 protein-aspects targets. Those proteins are in the training split, so they are not
  added to test.
- On every remaining protein-aspect, the annotations equal those of a test split regenerated from the GOA snapshots
  with the 13-code rule.
- Of the test annotations, 0.0 / 0.8 / 0.0% (MFO / BPO / CCO) were already known at CAFA 5's t0 (2023-08-14),
  against 0.3 / 1.0 / 9.0% when only the 8 low-throughput codes counted.

**Files.** Each archive has the layout of the earlier releases: `{train,val,test}.txt`, `*_annotations.tsv`
(`EntryID`, `term`, `aspect`), `*_sequences.fasta`, `IA.txt`, `go.obo` and `go-basic.obo` (GO 2023-01-01), and
`test.csv`. The NK/LK metadata follow the 13-code rule: in `test.txt` (and in `val.txt` for the temporal validation
sets) the columns `temporal_is_nk`, `temporal_is_lk`, `temporal_{nk,lk}_aspects_<ASPECT>` and
`temporal_similarity_stratified_category`; in `test.csv` the columns `LK` and `NK_easy` / `NK_intermediate` /
`NK_hard` / `NK_remote`. `test.csv` also has the low-homology subsets (`seq_30` … `seq_95`; identity to train+val), as
before; 54 test proteins are in `seq_30`.

To score, evaluate per aspect on the proteins that have test annotations in that aspect, with the bundled `IA.txt` for
the weighted metrics, and exclude the root terms (paper guide, Section 5).

**Provenance.** Built from the unrestricted releases by `scripts/build_13code_releases.py`. The 13-code target aspects
are the `val.txt` / `test.txt` of `profuse create-split temporal` run on GOA snapshots rebuilt with the 13 codes. Since
profuse PR #242 the 13 codes are the default of `create-split temporal`; earlier versions need
`--exp-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP`.

### profuse-cafa3

The CAFA 3 benchmark in the profuse layout, with GO release 2016-01-16. The test set holds the CAFA 3 evaluation
targets. The six archives are the unrestricted CAFA3 releases below; the final CAFA 5 changes do not apply to them.

- **Test (all six archives):** 3,328 proteins (MFO / BPO / CCO = 1,085 / 2,130 / 1,094) and 74,507 annotations
  (7,995 / 53,154 / 13,213).
  - These are the CAFA 3 leaf annotations (`data/benchmarks/cafa3/test_annotations.tsv`), propagated within each
    aspect over `is_a` and `part_of` with the pipeline's own propagation, without the roots.
  - 145 leaf rows have an empty aspect, because their terms are missing from the 2016 GO release. The earlier releases
    kept them the same way, and the evaluator ignores them.
  - The test set is not restricted to the training label space: restricting it to the min10 or min50 training terms
    gives back the earlier cut test files exactly (the builder asserts this).
- **Validation.** The `_random_tv` and `_seqsim_s30_tv` archives split the training proteins 90/10, at random or at
  30% sequence identity. `-L-min10` and `-L-min50` keep the empty validation files of the earlier releases.
- **`IA.txt`** is the information accretion used in the paper (`data/benchmarks/cafa3/IA_computed.txt`); without it,
  profuse computes IA from the archive's own filtered training split, and the weighted metrics change.
- **`test.csv`** is the CAFA3 low-homology manifest (`data/benchmarks/cafa3/test.csv`): `seq_30` has 267 proteins
  below 30% identity to the full CAFA 3 training set. It is the same in every archive, including the seqsim splits,
  as in the paper's results.

### cafa5-official-nklk

The official CAFA 5 ground truth for the No-knowledge (NK) and Limited-knowledge (LK) settings, repackaged in the
profuse layout, to score a model trained on a profuse-cafa5 release against the CAFA 5 evaluation with
`profuse evaluate`. The archive has only a test split.

**Source and license.** CAFA 5 Evaluation Data, Zenodo
[10.5281/zenodo.20186533](https://doi.org/10.5281/zenodo.20186533), CC BY 4.0. Cite it with De Paolis Kaluza et al.,
*Advances in protein function prediction from the fifth CAFA challenge*, bioRxiv 2026,
[10.64898/2026.04.27.716980](https://doi.org/10.64898/2026.04.27.716980). Known annotations at t0 = 2023-08-14;
ground truth collected 2025-03.

| File | Content |
| --- | --- |
| `test_annotations.tsv` | `eval_terms_no_knowledge_2025_03.tsv` + `eval_terms_limited_2025_03.tsv`, without the three roots |
| `test_sequences.fasta` | target sequences from CAFA 5's `testsuperset.fasta` |
| `test.txt` | `temporal_is_nk`, `temporal_is_lk`, `temporal_{nk,lk}_aspects_<ASPECT>` (column names as in profuse-cafa5) |
| `test.csv` | subset manifest: `NK`, `LK`, `profuse_train_overlap_<ASPECT>` |
| `IA.txt` | official `IA_t0.tsv` (not the profuse-cafa5 `IA.txt`) |
| `go-basic.obo` | official GO 2023-01-01, the same file as in profuse-cafa5 |
| `toi.txt` | official terms of interest, `toi_2025_03.tsv` |
| `non_toi_terms.txt` | the 3,797 terms of `go-basic.obo` outside `toi.txt`, one per line |

4,011 proteins and 79,723 annotations. Cells are proteins / annotations.

| | MFO | BPO | CCO | all |
| --- | ---: | ---: | ---: | ---: |
| NK | 541 / 4,276 | 1,054 / 24,473 | 1,041 / 10,422 | 1,717 / 39,171 |
| LK | 633 / 4,740 | 1,185 / 27,829 | 841 / 7,983 | 2,294 / 40,552 |

**Differences from the Zenodo files.**

- NK and LK share one annotation file. No protein is in both; the setting is in `test.txt` and `test.csv`.
- The root terms are removed, as in the other profuse releases (5,300 rows). Five LK MFO protein-aspects had only the
  MFO root (O14355, O94478, O94730, P78813, Q9UUD0). They are gone, and four of these proteins have no other aspect,
  so LK has 2,294 proteins rather than 2,298. The official evaluator drops these five protein-aspects as well.
- The Partial-knowledge setting is not included.
- The sequences equal the profuse-cafa5 ones for the 2,464 targets that are also in profuse-cafa5.

**Overlap with profuse-cafa5.** 2,005 of the targets are profuse-cafa5 training proteins, 46 are validation proteins
and 424 are test proteins. Most of the training proteins are LK targets, scored in an aspect that has no training
annotations. `profuse_train_overlap_<ASPECT>` flags the protein-aspects that do have profuse-cafa5 training
annotations in the scored aspect: NK 10 (BPO 4, CCO 6) and LK 83 (MFO 8, BPO 43, CCO 32).

**Scoring.** CAFA 5 scores only the terms of interest. `non_toi_terms.txt` lists the rest (3,633 of the 3,797 terms
are obsolete in GO 2025-03-16). `--exclude-terms` takes a comma-separated list, so join the file:

```bash
R=data/releases_final/staging/cafa5-official-nklk
profuse evaluate $R/test_annotations.tsv predictions_MFO.csv \
  --go-obo $R/go-basic.obo --ia-file $R/IA.txt --propagate-mode fill --th-step 0.001 \
  --allow-orphans False --exclude-generic True --exclude-terms "$(paste -sd, $R/non_toi_terms.txt)" \
  --test-subset-manifest $R/test.csv --test-subset NK --test-subset LK
```

The `subset_NK/` and `subset_LK/` result folders then correspond to the official NK and LK evaluations (profuse
`fd86240` or later, which has the evaluation fix of PR #239). The official run is the `cafaeval` command of the paper
guide's Section 9. Check recorded with the release: scoring the profuse-cafa5 min10 DIAMOND baseline on this archive
reproduces the official CAFA-evaluator-PK F_max, weighted F_max, S_min and weighted S_min exactly in MFO, BPO and CCO,
for NK and for LK.

## Unrestricted releases (`data/releases_unrestricted/`)

These archives replace the test split of each label-space variant with the **full benchmark test set**. Within a
family (CAFA3, CAFA5), every release ships byte-identical test files, so a model is always scored on the same proteins
and labels; the variants differ only in their train/validation files and in the training label space. In the earlier
releases (`data/releases/`), each variant's test annotations were restricted to its training vocabulary, which removed
rare test terms that no model with that vocabulary can predict and inflated scores, more for min50 than for min10.

| Archive | Train / val source | Train | Val | Test |
| --- | --- | ---: | ---: | ---: |
| `profuse-cafa3-L-min10` | `data/releases/staging/profuse-cafa3-L-min10` | 66,840 | – | 3,328 |
| `profuse-cafa3-L-min50` | `data/releases/staging/profuse-cafa3-L-min50` | 66,840 | – | 3,328 |
| `profuse-cafa3-L-min10_random_tv` | `data/benchmarks/profuse-cafa3-l-min10_random_tv` | 60,156 | 6,684 | 3,328 |
| `profuse-cafa3-L-min10_seqsim_s30_tv` | `data/benchmarks/profuse-cafa3-l-min10_seqsim_s30_tv` | 60,150 | 6,690 | 3,328 |
| `profuse-cafa3-L-min50_random_tv` | `data/benchmarks/profuse-cafa3-l-min50_random_tv` | 60,156 | 6,684 | 3,328 |
| `profuse-cafa3-L-min50_seqsim_s30_tv` | `data/benchmarks/profuse-cafa3-l-min50_seqsim_s30_tv` | 60,054 | 6,786 | 3,328 |
| `profuse-cafa5` | `data/benchmarks/profuse-cafa5` | 140,737 | 1,610 | 606 |
| `profuse-cafa5-L-min10` | `data/releases_unrestricted/_work/profuse-cafa5-l-min10_export` (from `data/benchmarks/profuse-cafa5-l-min10/dataset.h5`) | 140,737 | 1,610 | 606 |
| `profuse-cafa5-L-min50` | `data/benchmarks/profuse-cafa5-l-min50` | 140,732 | 1,610 | 606 |
| `profuse-cafa5-L-min10_random_tv` | `data/benchmarks/profuse-cafa5-l-min10_random_tv` | 126,663 | 14,074 | 606 |
| `profuse-cafa5-L-min10_seqsim_s30_tv` | `data/benchmarks/profuse-cafa5-l-min10_seqsim_tv` (30% split) | 126,673 | 14,064 | 606 |

The train and validation files are copied unchanged, with one exception: the `dataset.h5` export for CAFA5 min10
carried root GO terms, which were removed to match the other releases. Its non-root counts (5,026,585 train and 57,003
val annotations) match the paper's dataset table. The one new file is **`IA.txt`**, the information-accretion file used
in the paper: `data/benchmarks/cafa3/IA_computed.txt` for CAFA3 and `data/benchmarks/cafa5/IA.txt` for CAFA5.
`profuse benchmark run` picks up a bundled `IA.txt` automatically.

**CAFA3 test set:** as in [profuse-cafa3](#profuse-cafa3) above.

**CAFA5 test set:** 606 proteins (MFO / BPO / CCO = 466 / 493 / 475 by the file's aspect column) and 23,758
annotations, the `data/benchmarks/profuse-cafa5` test annotations unchanged. The evaluator scores 460 / 489 / 475
proteins, because 10 rows carry an aspect label that `go-basic.obo` places in another namespace.

- **ID fix.** The earlier `profuse-cafa5` export named 15 test proteins `X_1` in `test_sequences.fasta`, `test.txt` and
  `test.csv`, while `test_annotations.tsv` used `X`. These proteins also appear in the validation split. The mismatch
  made loaders drop them, which is why `profuse-cafa5-l-min10` had only 446 / 474 / 461 test proteins. All files now
  use the original IDs.
- `test.csv` merges the LK/NK/structure columns of `data/benchmarks/profuse-cafa5/test.csv` with `seq_*` flags for all
  606 proteins (`outputs/baselines_lowhom/profuse-cafa5_test_full_trainvalref.csv`: `test_trainvalref.csv`, extended
  with 16 proteins using the identity to train+val stored in `test.txt`). None of the 16 is below 30%, so `seq_30` has
  60 proteins.

**Loading note.** 15 CAFA5 proteins are listed in both the validation split (annotations up to t1) and the test split
(annotations gained between t1 and t2). The generic split loader (any dataset name other than `profuse-cafa5`) keeps
all 1,610 validation and 606 test records; the registered `profuse-cafa5` loader keeps these proteins only in test, so
validation has 1,595 records. Test sets are complete either way.

**Checks recorded with the release.** Every release loads with all test proteins annotated and sequenced (3,328 /
606), and train/val counts match the sources. `profuse benchmark run <release dir> <predictions>` with the bundled IA
and OBO reproduced the unrestricted scores of CAFA3 min10 random ESM1b-MLP BPO (All and Low-hom.), CAFA5 min10 C5 BPO
and CAFA5 min50 BLASTp BPO (All and Low-hom.).

## Cut releases (`data/releases_cut/`)

The earlier evaluation protocol: each release's test annotations are the full test set above restricted to the
release's training label space, the set of (term, aspect) pairs in the parent's training annotations (min10 or min50).
Every other file equals the unrestricted release. The train/val repartitions use their parent's label space; the
unfiltered `profuse-cafa5` has no label-space cut and is not among them.

| Archive | Label space | Test proteins | Test annotations |
| --- | --- | ---: | ---: |
| `profuse-cafa3-L-min10`, `_random_tv`, `_seqsim_s30_tv` | min10 | 3,328 | 73,400 |
| `profuse-cafa3-L-min50`, `_random_tv`, `_seqsim_s30_tv` | min50 | 3,328 | 70,545 |
| `profuse-cafa5-L-min10`, `_random_tv`, `_seqsim_s30_tv` | min10 | 605 | 23,454 |
| `profuse-cafa5-L-min50` | min50 | 605 | 22,463 |

CAFA3 keeps the 145 test rows with an empty aspect. One CAFA5 test protein has no term in either label space; it stays
in the test FASTA and metadata without test annotations. The CAFA3 min10/min50 and CAFA5 min50 cut test files equal the
files of `data/benchmarks/` exactly (the builder asserts this); CAFA5 min10 restores the 15 test proteins (744
annotations) that the earlier `profuse-cafa5-l-min10` test split lost. The paper reports unrestricted and final test
sets, not these.
