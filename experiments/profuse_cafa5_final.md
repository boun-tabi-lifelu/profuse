# profuse-cafa5 final release: target-aspect val/test under the CAFA 5 evidence rule

The final profuse-cafa5 releases change only the validation and test sets. Training files, `IA.txt` and the GO
files are unchanged, so every trained model stays valid. This guide covers why the change was needed, how the
releases are built, how they compare with the official CAFA 5 evaluation, and where all paper models and predictions
are collected.

## Why

**Split bug.** `TemporalSplit._classify_interval` (`profuse/data/split.py`) chose each protein's NK/LK target aspects
correctly. It then deep-copied the protein's whole newer-snapshot record into val/test. As a result:

- LK proteins were scored in aspects they already had annotations in.
- A val protein that became LK in test repeated its val terms there (591 pairs).
- Aspects with only high-throughput annotations came along as well.

**Evidence codes.** The snapshots keep 13 codes. The split used only 8 (EXP IDA IPI IMP IGI IEP TAS IC) to decide
targets, but wrote annotations with all 13 into val/test. CAFA 5 counts all 13, including HTP HDA HMP HGI HEP, both
as prior knowledge and as new annotations.

- **Written sources.**
  - CAFA 5 preprint (De Paolis Kaluza et al. 2026, bioRxiv 10.64898/2026.04.27.716980), Appendix B.2, Table A1.
  - CAFA 6 organizer code (github anphan0828/democafa_package, `constants.py` `EXPERIMENTAL`).
  - CAFA 1/2 predate the high-throughput codes (GO added them in 2018). CAFA 3 does not state its codes.
- **Released CAFA 5 data**, checked against our GOA 2023-07-12 snapshot (5 weeks before CAFA 5 t0):
  - `known_t0` contains 100% of terms supported only by high-throughput codes.
  - None of the 1,717 NK proteins and none of the 2,664 LK aspects had high-throughput annotations before t0.
  - 190 NK and 125 LK ground-truth protein-aspects have only high-throughput support (current QuickGO evidence).
- **Released CAFA 6 data.** `PK_known` and the Kaggle train set contain HTP-only terms at the same rate as
  experimental ones. Annotations created in the challenge window reach its ground truth (high-throughput 19/20).

## What changed

Each protein keeps only its target aspects under the 13-code rule. The annotation rows are the earlier ones: on every
kept protein-aspect they are identical to a test split regenerated from the GOA snapshots with the 13-code rule.

| | earlier | final |
| --- | ---: | ---: |
| test proteins | 606 | 582 (NK 181, LK 401) |
| test annotations (propagated, no roots) | 23,758 | 10,916 |
| test MFO / BPO / CCO proteins | 460 / 489 / 475 | 257 / 300 / 231 |
| val proteins (`profuse-cafa5`) | 1,610 | 1,563 |
| low-homology (`seq_30`) test proteins | 60 | 54 |
| test pairs known at CAFA 5 t0 (MFO / BPO / CCO) | 0.3 / 1.0 / 9.0% (8-code target aspects) | 0.0 / 0.8 / 0.0% |

The 13-code rule, compared with the 8-code target aspects:

- 48 test protein-aspects drop out (34 CCO), because their aspect already had high-throughput annotations.
- 56 move from NK to LK.
- 2 would be added, but those proteins are in train, so they are not added.

The `_tv` releases keep their random / sequence-similarity validation splits.

## Build

1. **GOA snapshots.** Rebuild the three snapshots with the documented flags: `create-dataset`,
   `--evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC
   --seq-sources current-swissprot,cafa5 --go-version 2023-01-01 --filter-cafa5`, for GOA 2022-11-17, 2023-07-12
   and 2023-12-04.
   - Build them one at a time: each peaks near 500 GB.
   - The 2026-11 rebuild is in `/var/tmp/guludogan/profuse_data/benchmarks/cafa5_t{0,1,2}_filtered`, with Swiss-Prot
     2026_03 sequences.
2. **13-code split.** Run on the fixed split code: branch `fix/temporal-split-new-annotations`, worktree
   `../profuse-temporal-split-fix`.

   ```bash
   PROFUSE_DATA_DIR=/var/tmp/guludogan/profuse_data python -m profuse.cli create-split temporal \
     --dataset cafa5_t0_filtered --dataset-2 cafa5_t1_filtered --dataset-3 cafa5_t2_filtered \
     --output /var/tmp/guludogan/profuse_data/benchmarks/profuse-cafa5-fixed-htp \
     --exp-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP
   cp /var/tmp/guludogan/profuse_data/benchmarks/profuse-cafa5-fixed-htp/{val,test}.txt data/releases_final/_work/flags_13code/
   ```

3. **Releases.** `python scripts/build_13code_releases.py` filters the unrestricted releases
   (`data/releases_unrestricted/staging`) to the 13-code target aspects. It also rewrites the NK/LK metadata
   (`test.txt` / `val.txt` NK/LK columns, `test.csv` `LK` / `NK_*`). Outputs go to `data/releases_final/`:
   - 5 zips: `profuse-cafa5`, `-L-min10`, `-L-min50`, `-L-min10_random_tv`, `-L-min10_seqsim_s30_tv`
   - `SHA256SUMS`, `stats.json`
   - `README.md`, the dataset card
4. **Upload.** The zips, README and checksums went to the private HF dataset repo `lifelu/profuse-datasets-final`
   (2026-11-05; hashes verified). `profuse/data/builtin.py` still points at the earlier GitHub release.
5. **Paper.** `outputs/paper_final/make_dataset_stats_tex.py` writes
   `profuse-oup/experiments/unrestricted_scores/dataset_stats/cafa5_temporal_final.tex`. The appendix
   (`appendix/datasets.tex`) shows it on a new page after the earlier CAFA5 table, which stays.

Intermediate checks are in `outputs/split_filter/`:

- `filter_target_aspects.py` and `filter_13code_targets.py`: the 8-code and 13-code filters.
- `compare_8code_vs_13code.md`: the 8- vs 13-code comparison.
- `/var/tmp/guludogan/profuse_data/report/split_fix_report.md`: old vs regenerated split.

## Comparison with the official CAFA 5 scores

Seven min10 models were scored on the earlier and final test sets and compared with their official CAFA 5 NK/LK
scores (CAFA-evaluator-PK, `outputs/cafa5_nklk`):

- MMseqs2 and DIAMOND
- ProteinCNN One-hot and ESM, SPROF-GO, PFresGO and LatentFusion, each as 5-seed means

The scoring used S13 options, with the 15 val∩test proteins dropped. Results are in
`outputs/split_filter/cafa5_comparison.md`.

| test set | rank agreement (mean ρ, F_max,w) | F_max,w gap | S_min,w gap |
| --- | ---: | ---: | ---: |
| earlier, all | 0.86 | +0.033 | +4.3 |
| final (13-code), all | 0.83 | +0.026 | +0.9 |
| earlier, LK | 0.82 | +0.049 | +6.1 |
| final (13-code), LK | 0.74 | +0.040 | +0.9 |

Gaps are our score minus CAFA 5's, averaged over models and aspects.

- The fix mostly changes levels, especially S_min. Model rankings stay about the same.
- Two differences remain:
  - LK MFO scores sit about 0.1 above CAFA 5's for every model.
  - On profuse, the protein-language-model methods beat alignment in MFO and BPO NK; on CAFA 5, alignment comes out
    on top.

## All paper models, predictions and scores

`outputs/paper_final/` collects them as symlinks (see its `README.md` and `index.csv`):

- 706 prediction files across CAFA5 min10/min50 and the CAFA3 variants
- 583 linked trained runs
- the score directories the paper tables were read from

The inventory comes from the table scripts: `profuse-oup/experiments/new_methods/make_tables.py` (run locations),
`outputs/paper_unrestricted/` (CAFA3 split sensitivity, drift), `outputs/baselines_lowhom/` (S13 baselines) and
`outputs/auprt_exact/jobs.tsv` (AUPR_t term bins).

## Open items

- **Rescoring.** All paper models on the final test set with root terms excluded (`profuse evaluate … --exclude-generic
  True --allow-orphans False` on branch `fix/evaluation`) was started and then stopped. Only the preliminary scores
  above exist.
- **Prediction gaps: done 2026-11-05.** The CrossAttnFusion and LatentFusion predictions lacked the 15 val∩test
  proteins. All 153 affected files now have patched copies (`outputs/paper_final/patch_predictions.py`), with rows from
  the same checkpoints: `predictions/cafa5_nklk/`, plus `predictions/paper_final_x15/` from 95 new inference runs.
  Checked against the originals on shared proteins: agreement to 0.001, the inference score floor.
- **Unpushed branch.** `fix/temporal-split-new-annotations` is local and has no PR. Its default `exp_codes` is
  still the 8-code set.
- **Paper text.** `profuse-oup` still calls NK/LK "qualifying annotations". The new appendix paragraph states the
  13-code rule.
