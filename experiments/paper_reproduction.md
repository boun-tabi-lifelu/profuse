# Reproducing the profuse paper experiments

This guide gives the commands behind the paper's results: data and embeddings, training of every primary
configuration and recipe variant, inference, evaluation, alignment baselines, homology combinations, seed ensembles
and the official CAFA 5 scoring. Each setting comes from the run configs, run scripts and logs of the reported runs;
the source of each is named next to the command. Where a producing command was not recorded, the guide says so
(see [Not reproducible or not found](#not-reproducible-or-not-found)).

All commands run from the repository root on branch `paper/reproduction`. The Hydra entry points are Python modules
(`python -m profuse.train`, `profuse.inference`, `profuse.baseline`, `profuse.ensemble`); `profuse evaluate` is the
click CLI (`python -m profuse.cli evaluate` is the same command).

Contents:

1. [Environment and code version](#1-environment-and-code-version)
2. [Data and embeddings](#2-data-and-embeddings)
3. [Training](#3-training)
4. [Inference](#4-inference)
5. [Evaluation](#5-evaluation)
6. [Alignment baselines](#6-alignment-baselines)
7. [Homology combinations (+WS, +LD)](#7-homology-combinations-ws-ld)
8. [Seed ensembles and the CAFA 5 stacking](#8-seed-ensembles-and-the-cafa-5-stacking)
9. [Official CAFA 5 scoring (cafaeval)](#9-official-cafa-5-scoring-cafaeval)
10. [What was validated on this branch](#10-what-was-validated-on-this-branch)
11. [Not reproducible or not found](#not-reproducible-or-not-found)

## 1. Environment and code version

**Environment.** The runs used one conda environment built from `env.yml` with profuse installed in editable mode
(`pip install -e .`): Python 3.10.13, PyTorch 2.7.1+cu126. Install this branch the same way so that `profuse` and
`python -m profuse.*` import it. External tools: DIAMOND 2.1.11 and Foldseek (version string `10.941cd33`) in the same
environment, MMseqs2 (commit `76da68ad7577378410c075049e18666fcc94f8d1`), BLAST+ 2.17.0. The official CAFA 5 scoring
uses a separate environment with the CAFA-evaluator-PK fork ([Section 9](#9-official-cafa-5-scoring-cafaeval)).

```bash
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1   # the runs logged offline or with W&B disabled
```

**Code version.** Every reported score was computed with the evaluator at commit `fd86240` (`profuse evaluate`; checkouts
`profuse-eval-fd86240` and `profuse-main`). Training and prediction ran from the code below. This branch starts from
`e12aec1` (`fd86240` plus the label-diffusion refactor of #245) and adds the configs and the helper scripts in
`experiments/scripts/paper/`, so the commands use the current config names.

| Runs | Code that trained / predicted them | Name at run time |
|---|---|---|
| ProteinCNN (One-hot, ESM) on profuse-cafa5, seeds 1-5 | branch `feat/sprof-go-esm1b` (worktree `profuse-sprof-go`; merged as `689fec3`, #235) | `deepgoplus`, `deepgoplus_w_esm1b` |
| AttnPoolMLP, SPROF-GO recipe (BCE and MCLoss) | branch `feat/sprof-go-esm1b` | `sprof_go_esm1b` (renamed `attn_pool_mlp_esm1b` in `bfad5d0`, #238) |
| CrossAttnFusion, PFresGO recipe (anc2vec, SBERT, Index) | branch `feat/pfresgo` (worktree `profuse-pfresgo`, before the rename in `b250544`; merged as `22521b5`, #236) | `pfresgo_esm1b_{anc2vec,sbert,index}` |
| LatentFusion (anc2vec, SBERT, Index) | `main` at `89d0b5d` (worktree `profuse-lf-clean`), from the published run configs | `protein_go_fusion_*` run configs |
| MeanPoolMLP (CAFA 5 and CAFA3, clean residue-mean stores); AttnPoolMLP and CrossAttnFusion with the shared recipe | `main` checkout at `fd86240` | `esm_precomputed_preset`, `attn_pool_mlp_esm1b`, `cross_attn_fusion_esm1b_anc2vec` |
| StructGNN (One-hot, ESM) on PDBch; Foldseek | `main` at `fd86240` plus an uncommitted change (10 A contact-map edges, labels taken from the record; `outputs/deepfri_pdbch_seeds/code_state.txt`) | `deepfri`, `deepfri_esm` |
| ProteinCNN on CAFA3 min50 (DeepGOCNN comparison), seeds 0-2 | the main checkout on 2026-09-26/27, then at `c1d2601` (branch `feature/loss`; uncommitted changes not recorded) | `deepgoplus` |
| +WS, +LD, zero-prior LD | branch `feat/sprofgo-combiner` (`89d4dea`; `LabelDiffusionCombiner`), ported onto #245 as `feat/sprofgo-combiner-aligner` (`6681cf3`, merged into this branch) | `run_combiners.py` combiners `deepgoplus`, `sprofgo_ours`, `sprofgo_ours_noprior` |
| CAFA 5 NK/LK predictions | branch `scoring/cafa5-nklk` (`903706e`) | |

What differs on this branch from the code of those runs, as far as it touches the commands here:

- `1c023ca` (#237) masks padding in ReducePooling and in the live ESM/InterPLM/InterProt encoders. The SPROF-GO-recipe,
  PFresGO-recipe and ProteinCNN (ESM) runs predate it; they read precomputed residue embeddings.
- `e12aec1` (#245) runs label diffusion through an aligner object. The paper's +LD ran with the `LabelDiffusionCombiner`
  of `feat/sprofgo-combiner`; this branch merges its port onto #245 (`feat/sprofgo-combiner-aligner`), which adds the
  combiner as `ensemble_combiner=sprofgo` and reproduces the stored scores
  ([Section 10](#10-what-was-validated-on-this-branch)).
- The StructGNN configs and the `StructureDataset` label fix are added here ([Section 3.9](#39-structgnn-one-hot-esm-on-pdbch)).

## 2. Data and embeddings

**Benchmarks.** profuse-cafa5 is built from UniProt-GOA with `profuse download-dataset`, `profuse create-dataset` and
`profuse create-split` (supplementary Section S2 and its dataset listing; [README.md](../README.md), sections 2-2.4).
The released archives (`profuse-cafa5`, `profuse-cafa5-L-min10`, `-L-min50`, the `_random_tv` / `_seqsim_s30_tv`
repartitions, the six profuse-cafa3 archives and `cafa5-official-nklk`) come with a README and `SHA256SUMS`;
[Section 2.1](#21-data-releases) builds the release directories that scoring reads and has their dataset cards.
Directories used below:

| Path | Content | Used for |
|---|---|---|
| `data/benchmarks/profuse-cafa5-l-min10` | earlier profuse-cafa5 min10 release (`dataset.h5`) | training (all CAFA 5 models) |
| `data/benchmarks/profuse-cafa5` | earlier profuse-cafa5, all terms (606 test proteins) | alignment baselines, +LD reference, inference dataset |
| `data/releases_final/staging/profuse-cafa5` | final release: test GT (582 proteins), `IA.txt`, `test.csv` | scoring |
| `data/benchmarks/profuse-cafa3-l-min{10,50}`, `..._{random,seqsim_s30}_tv` | CAFA3 releases | CAFA3 training |
| `data/releases_unrestricted/staging/profuse-cafa3-L-min10` | CAFA3 unrestricted test GT, `test.csv` | CAFA3 scoring |
| `data/benchmarks_dep/PDBch` | PDBch (DeepFRI release) without `go-basic.obo`, so labels are not propagated at load time | StructGNN, Foldseek |

The final profuse-cafa5 releases change only the validation and test sets; training files, `IA.txt` and the GO files
are those of the earlier releases the models were trained on. The CAFA 5 GO release is
`data/benchmarks/cafa5/go-basic.obo` (2023-01-01); its `IA.txt` equals the final release's `IA.txt`.

### 2.1 Data releases

| Directory | Releases | Built by | Used here for |
|---|---|---|---|
| `data/releases/` | earlier `profuse-cafa3-L-min10`, `-L-min50` (test cut to the training label space) | `scripts/export_split_dataset.py` + `scripts/package_split_dataset.py` | input of the unrestricted CAFA3 min10/min50 releases |
| `data/releases_unrestricted/` | 11 label-variant releases, full test sets | `scripts/build_label_variant_releases.py --protocol unrestricted` | CAFA3 scoring ground truth and `test.csv`; CAFA3 inference datasets |
| `data/releases_cut/` | 10 label-variant releases, test cut to each label space (the earlier protocol) | `scripts/build_label_variant_releases.py --protocol cut` | not used by the reported scores |
| `data/releases_final/` | 5 final profuse-cafa5 releases, the 6 unrestricted CAFA3 releases, `cafa5-official-nklk` | `scripts/build_13code_releases.py`, `scripts/build_cafa5_official_release.py` | profuse-cafa5 scoring ground truth, `IA.txt`, `test.csv` |

Each directory holds `staging/<name>/` (the release contents), `<name>.zip` and `SHA256SUMS`. The archives were
uploaded to private Hugging Face dataset repositories (`lifelu/profuse-datasets-unrestricted`, `-cut` and `-final`);
the registered benchmark URLs of `profuse/data/benchmarks/builtin.py` still point to the earlier GitHub release.

**Building the releases.** The scoring ground truths, `IA.txt` files and `test.csv` manifests are read from `data/releases_final/staging/profuse-cafa5` and `data/releases_unrestricted/staging/<release>`. They are built
from the benchmark directories under `data/benchmarks/` (the table above, plus `cafa3/`, `cafa5/` and the earlier
CAFA3 releases `data/releases/staging/profuse-cafa3-L-min{10,50}`, which `scripts/export_split_dataset.py` wrote from
the `dataset.h5` files, as described in the earlier guide `experiments/cafa3_label_variant_release_min10_min50.md`,
which this section supersedes). Sources:
`scripts/build_label_variant_releases.py` and `build_13code_releases.py` (branch
`experiments/paper-writeups-and-release-builders`) and `build_cafa5_official_release.py` (untracked in the main
checkout), all three with their paths turned into arguments here;
`data/releases_unrestricted/_work/export_min10.log`, `experiments/deepgoplus_family.md` and
`experiments/cafa3_label_variant_release_min10_min50.md` as on branch `experiments/paper-writeups-and-release-builders`
(the `seq_*` extension and the unrestricted/cut protocols; earlier versions of both guides were in this repository
and are superseded by this section), and the scripts and logs of the 2026-11 GOA rebuild (`goa/fetch.sh`,
`rerun_profuse_cafa5.sh`, `logs/create_split_profuse-cafa5-fixed-htp.log` in its data root).

```bash
# 1) CAFA5 min10 train/val files from dataset.h5, root terms kept (the builder removes them)
python -m profuse.export_split_dataset data/benchmarks/profuse-cafa5-l-min10 --go-obo data/benchmarks/cafa5/go-basic.obo \
  --output-dir data/releases_unrestricted/_work/profuse-cafa5-l-min10_export --verbose
# 2) seq_* flags (identity to train+val) for all 606 profuse-cafa5 test proteins: test_trainvalref.csv covers 590,
#    the other 16 get theirs from the identity stored in test.txt
mkdir -p outputs/baselines_lowhom
python - <<'EOF'
import pandas as pd
B = "data/benchmarks/profuse-cafa5"
full = set(pd.read_csv(f"{B}/test_annotations.tsv", sep="\t").EntryID)
ref = pd.read_csv(f"{B}/test_trainvalref.csv")
t = pd.read_csv(f"{B}/test.txt")   # a CSV despite the extension
t["uid"] = [u[:-2] if u not in full and u.endswith("_1") and u[:-2] in full else u for u in t.uid]
x = t.set_index("uid")["temporal_similarity_stratified_seq_max_to_reference"]
add = pd.DataFrame({"uid": sorted(full - set(ref.uid))})
for thr in (30, 40, 50, 70, 95):
    add[f"seq_{thr}"] = [bool(x[u] < thr / 100) for u in add.uid]
for c in ("seq_hard", "seq_medium", "seq_easy"):
    add[c] = False
pd.concat([ref, add[ref.columns]]).to_csv("outputs/baselines_lowhom/profuse-cafa5_test_full_trainvalref.csv", index=False)
EOF
# 3) the 11 unrestricted releases (data/releases_unrestricted/) and the 10 cut releases (data/releases_cut/)
python scripts/build_label_variant_releases.py --protocol unrestricted
python scripts/build_label_variant_releases.py --protocol cut
# 4) 13-code target aspects: GOA 2022-11-17 / 2023-07-12 / 2023-12-04 (UniProt GOA releases 212 / 216 / 218) rebuilt
#    with the 13 codes, then the temporal split; in a separate data root, each snapshot peaks near 500 GB
G=goa_rebuild; EV=EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC
mkdir -p $G/benchmarks && ln -s $PWD/data/benchmarks/cafa5 $G/benchmarks/cafa5          # CAFA 5 superset (--filter-cafa5)
for x in t0:2022-11-17:212 t1:2023-07-12:216 t2:2023-12-04:218; do
  IFS=: read t d n <<< "$x"; mkdir -p $G/raw/goa/release_$d
  curl -L -o $G/raw/goa/release_$d/goa_uniprot_all-$d.gaf.gz \
    http://ftp.ebi.ac.uk/pub/databases/GO/goa/old/UNIPROT/goa_uniprot_all.gaf.$n.gz
  PROFUSE_DATA_DIR=$G profuse create-dataset --name cafa5_${t}_filtered --goa-version $d --evidence-codes $EV \
    --seq-sources current-swissprot,cafa5 --go-version 2023-01-01 --filter-cafa5 --max-workers 8 --output-dir $G
done
PROFUSE_DATA_DIR=$G profuse create-split temporal --dataset cafa5_t0_filtered --dataset-2 cafa5_t1_filtered \
  --dataset-3 cafa5_t2_filtered --exp-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP \
  --output $G/benchmarks/profuse-cafa5-13code
mkdir -p data/releases_final/_work/flags_13code
cp $G/benchmarks/profuse-cafa5-13code/{val,test}.txt data/releases_final/_work/flags_13code/
# 5) the five final profuse-cafa5 releases (data/releases_final/), then the six unrestricted CAFA3 archives
python scripts/build_13code_releases.py
cp -p data/releases_unrestricted/profuse-cafa3-*.zip data/releases_final/
grep profuse-cafa3 data/releases_unrestricted/SHA256SUMS >> data/releases_final/SHA256SUMS
# 6) the official CAFA 5 NK/LK ground truth in the profuse layout (Zenodo files of Section 9)
python scripts/build_cafa5_official_release.py --zenodo cafa5_eval_zenodo/full_evaluation
(cd data/releases_final && sha256sum cafa5-official-nklk.zip >> SHA256SUMS)
```

- Step 1: the paper's export did not propagate, because its OBO path (`data/benchmarks/cafa5/go-basic.obo`, taken from
  the profuse-cafa5 benchmark spec) was resolved inside the dataset directory, where no such file exists (export log:
  `go_obo_path exists: False`). On this branch, a relative `--go-obo` is resolved the same way. Without `--go-obo` the
  loader propagates with the `go-basic.obo` beside `dataset.h5` and drops the roots and one protein, and the export
  differs (590 instead of 591 test proteins). The exporter writes each protein's terms in Python set order, which
  depends on the string hash seed (`PYTHONHASHSEED`), so a re-export has the same rows in another order within each
  protein, and so do the `train_annotations.tsv` / `val_annotations.tsv` of the CAFA5 min10 releases built from it.
- Step 4: the snapshots were built with `main` at `89d0b5d` and split with branch `fix/temporal-split-new-annotations`
  (merged as #242, whose 13-code default this branch has). `current-swissprot` takes the Swiss-Prot release of the day
  (2026_03 for the paper), so a later rebuild can differ in proteins whose sequences changed.
- The release builders write `<out>/staging/<name>/`, `<name>.zip` and `SHA256SUMS`; `--release <name>` builds one
  release, and every input and output path is an argument (`--help`). How the stored `data/releases_final/SHA256SUMS`
  got its CAFA3 and `cafa5-official-nklk` lines was not recorded; the `cp`/`grep`/`sha256sum` lines above give the
  same file list in the same order, and its CAFA3 lines equal those of the unrestricted `SHA256SUMS`. The zips store file times, so a rebuilt
  archive matches the stored one in its members (names, CRC, sizes) but not byte for byte, except
  `cafa5-official-nklk.zip` (fixed times).
- Not recorded: the command that wrote `data/benchmarks/profuse-cafa5/test_trainvalref.csv` (2026-05-02; `seq_*`
  identity of the 590 min10 test proteins to train+val).

Validated on this branch by rebuilding into a scratch directory from the stored inputs (no GOA download or snapshot
rebuild):

- Step 1 gives the stored `_work/profuse-cafa5-l-min10_export` with the same 591 test proteins and the same
  annotation rows (5,288,373 train, 60,624 val, 24,091 test), in another order within proteins; the FASTA, id and
  OBO files are byte-identical. Step 2 gives `profuse-cafa5_test_full_trainvalref.csv` byte for byte.
- Step 3 with `--release profuse-cafa3-L-min10 --release profuse-cafa5` gives all 13 files of both
  `data/releases_unrestricted/staging` directories byte for byte (zip members equal); `--release
  profuse-cafa5-L-min10` from the step-1 re-export gives 11 of 13 files byte for byte and the two annotation files
  with the same rows in another order.
- Step 4's `create-split temporal`, run with this branch's code on the stored rebuilt snapshots (`--dataset` given as
  their paths), gives the stored flags (val 1,602 and test 584 proteins; same rows and columns, in another order).
- Step 5 (`--release profuse-cafa5`) from the rebuilt unrestricted `profuse-cafa5` and the stored flags gives the 13
  files of `data/releases_final/staging/profuse-cafa5` (the scoring ground truth, `IA.txt` and `test.csv`) and its
  `stats.json` entry byte for byte (zip members equal); from the flags of the step-4 rerun it gives the same 13 files
  byte for byte.
- Step 6 rebuilds `cafa5-official-nklk.zip` with the stored SHA-256 (`d3e418dd…`) and its 8 staging files byte for
  byte.

**Release contents.** The dataset cards kept next to the archives (`data/releases_final/README.md`,
`data/releases_unrestricted/README.md`, `data/releases_cut/README.md`), condensed. Counts are proteins with
annotations; train / validation / test cells of the final and unrestricted profuse-cafa5 releases are given as
final / unrestricted where they differ. `-L-min10` / `-L-min50` keep the GO terms with at least 10 / 50 training
proteins; `_random_tv` / `_seqsim_s30_tv` split the training proteins 90/10 at random or at 30% sequence identity.

| Archive | Train | Val | Test | Train / val source of the unrestricted release |
|---|---:|---:|---:|---|
| `profuse-cafa5` (all GO terms) | 140,737 | 1,563 / 1,610 | 582 / 606 | `data/benchmarks/profuse-cafa5` |
| `profuse-cafa5-L-min10` | 140,737 | 1,562 / 1,610 | 582 / 606 | `data/releases_unrestricted/_work/profuse-cafa5-l-min10_export` (step 1, from `dataset.h5`) |
| `profuse-cafa5-L-min50` | 140,732 | 1,560 / 1,610 | 582 / 606 | `data/benchmarks/profuse-cafa5-l-min50` |
| `profuse-cafa5-L-min10_random_tv` | 126,663 | 14,074 | 582 / 606 | `data/benchmarks/profuse-cafa5-l-min10_random_tv` |
| `profuse-cafa5-L-min10_seqsim_s30_tv` | 126,673 | 14,064 | 582 / 606 | `data/benchmarks/profuse-cafa5-l-min10_seqsim_tv` (30% split) |
| `profuse-cafa3-L-min10` | 66,840 | – | 3,328 | `data/releases/staging/profuse-cafa3-L-min10` |
| `profuse-cafa3-L-min50` | 66,840 | – | 3,328 | `data/releases/staging/profuse-cafa3-L-min50` |
| `profuse-cafa3-L-min10_random_tv` | 60,156 | 6,684 | 3,328 | `data/benchmarks/profuse-cafa3-l-min10_random_tv` |
| `profuse-cafa3-L-min10_seqsim_s30_tv` | 60,150 | 6,690 | 3,328 | `data/benchmarks/profuse-cafa3-l-min10_seqsim_s30_tv` |
| `profuse-cafa3-L-min50_random_tv` | 60,156 | 6,684 | 3,328 | `data/benchmarks/profuse-cafa3-l-min50_random_tv` |
| `profuse-cafa3-L-min50_seqsim_s30_tv` | 60,054 | 6,786 | 3,328 | `data/benchmarks/profuse-cafa3-l-min50_seqsim_s30_tv` |
| `cafa5-official-nklk` (final only; test only) | – | – | 4,011 | Zenodo 10.5281/zenodo.20186533 |

Within each family (CAFA3, CAFA5) every archive ships the same full test set, byte for byte: it is not restricted to
the training label space, so the variants differ only in their train/validation files and label space. The six CAFA3
archives of `data/releases_final/` are those of `data/releases_unrestricted/`, byte for byte (same `SHA256SUMS`
lines).

*profuse-cafa5 (final releases).* A temporal benchmark built from UniProt-GOA in the style of CAFA 5: training is the
GOA 2022-11-17 snapshot; validation and test hold the annotations proteins gain between GOA 2022-11-17 → 2023-07-12
and 2023-07-12 → 2023-12-04. GO release 2023-01-01; annotations are propagated over `is_a` and `part_of` without the
three root terms. The final archives supersede the earlier profuse-cafa5 releases; only validation and test differ
(training files, `IA.txt`, GO files and the `_tv` validation sets are unchanged), in two ways:

1. **Only each protein's target aspects are evaluated.** The earlier val/test files held a protein's whole newer
   annotation record, also in aspects it was already annotated in before the interval, so known annotations were
   scored as new (a limited-knowledge protein was scored in all three aspects, and a protein in both val and test
   repeated its val terms in test). Now a no-knowledge (NK) protein is scored in the aspects it gained annotations in,
   and a limited-knowledge (LK) protein only in its newly annotated aspects.
2. **The CAFA 5 evidence rule.** EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC **and the high-throughput codes HTP, HDA, HMP,
   HGI, HEP** count as experimental, both as prior knowledge and as new annotations (De Paolis Kaluza et al. 2026,
   bioRxiv 10.64898/2026.04.27.716980, Appendix B.2, Table A1; CAFA 6's organizer code uses it too). An aspect that
   already had high-throughput annotations before the interval (mostly CCO localisation screens) is not a target.

Test set (all final releases): 582 proteins and 10,916 annotations; cells are proteins / annotations.

| | MFO | BPO | CCO | all |
| --- | ---: | ---: | ---: | ---: |
| NK | 104 / 739 | 118 / 2,705 | 103 / 1,082 | 181 / 4,526 |
| LK | 153 / 908 | 182 / 4,293 | 128 / 1,189 | 401 / 6,390 |
| all | 257 / 1,647 | 300 / 6,998 | 231 / 2,271 | 582 / 10,916 |

Validation (`profuse-cafa5`): 1,563 proteins and 23,783 annotations; NK 447 proteins (MFO 215, BPO 298, CCO 189), LK
1,116 (MFO 597, BPO 351, CCO 294). Per-release counts: `data/releases_final/stats.json`. Against the earlier test set
(606 proteins, 23,758 annotations): restricting to target aspects removes 51.5% of the annotations; the 13-code rule
then removes 48 protein-aspects whose aspect already had high-throughput annotations (34 of them CCO) and 24 proteins,
moves 56 protein-aspects from NK to LK (high-throughput annotations in another aspect), and makes 2 protein-aspects
targets whose proteins are in the training split, so they are not added to test. On every remaining protein-aspect the
annotations equal those of a test split regenerated from the GOA snapshots with the 13-code rule. Of the test
annotations, 0.0 / 0.8 / 0.0% (MFO / BPO / CCO) were already known at CAFA 5's t0 (2023-08-14), against 0.3 / 1.0 /
9.0% when only the 8 low-throughput codes counted.

Files, as in the earlier releases: `{train,val,test}.txt`, `*_annotations.tsv` (`EntryID`, `term`, `aspect`),
`*_sequences.fasta`, `IA.txt`, `go.obo` and `go-basic.obo` (GO 2023-01-01), and `test.csv`. The NK/LK metadata follow
the 13-code rule: `test.txt` (and `val.txt` of the temporal validation sets) has `temporal_is_nk`, `temporal_is_lk`,
`temporal_{nk,lk}_aspects_<ASPECT>` and `temporal_similarity_stratified_category`; `test.csv` has `LK` and
`NK_easy` / `NK_intermediate` / `NK_hard` / `NK_remote`, and the low-homology subsets `seq_30` … `seq_95` (identity to
train+val; 54 test proteins in `seq_30`). Score per aspect on the proteins with test annotations in that aspect, with
the bundled `IA.txt` and the roots excluded ([Section 5](#5-evaluation)). Built from the unrestricted releases by
steps 4-5 above.

*profuse-cafa3.* The CAFA 3 benchmark in the profuse layout, GO release 2016-01-16; the test set holds the CAFA 3
evaluation targets. The final CAFA 5 changes do not apply.

- **Test** (all six archives): 3,328 proteins (MFO / BPO / CCO = 1,085 / 2,130 / 1,094) and 74,507 annotations
  (7,995 / 53,154 / 13,213): the CAFA 3 leaf annotations (`data/benchmarks/cafa3/test_annotations.tsv`) propagated
  within each aspect over `is_a` and `part_of` with the pipeline's own propagation, without the roots. 145 leaf rows
  have an empty aspect because their terms are missing from the 2016 GO release; the earlier releases kept them the
  same way, and the evaluator ignores them. Restricting the test set to the min10 or min50 training terms gives back
  the earlier cut test files exactly (the builder asserts this).
- **Validation.** `-L-min10` and `-L-min50` keep the empty validation files of the earlier releases.
- **`IA.txt`** is the IA of the paper (`data/benchmarks/cafa3/IA_computed.txt`); without it, profuse computes IA from
  the archive's own filtered training split, and the weighted metrics change.
- **`test.csv`** is the CAFA3 low-homology manifest (`data/benchmarks/cafa3/test.csv`): `seq_30` has 267 proteins
  below 30% identity to the full CAFA 3 training set; it is the same in every archive, including the seqsim splits, as
  in the paper's results.

*cafa5-official-nklk.* The official CAFA 5 ground truth of the No-knowledge (NK) and Limited-knowledge (LK) settings
in the profuse layout (test split only), to score a model trained on a profuse-cafa5 release against the CAFA 5
evaluation with `profuse evaluate`. Source: CAFA 5 Evaluation Data, Zenodo
[10.5281/zenodo.20186533](https://doi.org/10.5281/zenodo.20186533), CC BY 4.0; cite it with De Paolis Kaluza et al.,
*Advances in protein function prediction from the fifth CAFA challenge*, bioRxiv 2026,
[10.64898/2026.04.27.716980](https://doi.org/10.64898/2026.04.27.716980). Known annotations at t0 = 2023-08-14; ground
truth collected 2025-03.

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

4,011 proteins and 79,723 annotations (proteins / annotations):

| | MFO | BPO | CCO | all |
| --- | ---: | ---: | ---: | ---: |
| NK | 541 / 4,276 | 1,054 / 24,473 | 1,041 / 10,422 | 1,717 / 39,171 |
| LK | 633 / 4,740 | 1,185 / 27,829 | 841 / 7,983 | 2,294 / 40,552 |

- Differences from the Zenodo files: NK and LK share one annotation file (no protein is in both; the setting is in
  `test.txt` and `test.csv`). The root terms are removed (5,300 rows); five LK MFO protein-aspects had only the MFO
  root (O14355, O94478, O94730, P78813, Q9UUD0) and are gone, and four of these proteins have no other aspect, so LK
  has 2,294 proteins rather than 2,298 (the official evaluator drops these five protein-aspects as well). The
  Partial-knowledge setting is not included. The sequences equal the profuse-cafa5 ones for the 2,464 targets that
  are also in profuse-cafa5.
- Overlap with profuse-cafa5: 2,005 targets are profuse-cafa5 training proteins, 46 validation and 424 test proteins.
  Most of the training proteins are LK targets, scored in an aspect without training annotations;
  `profuse_train_overlap_<ASPECT>` flags the protein-aspects that do have profuse-cafa5 training annotations in the
  scored aspect: NK 10 (BPO 4, CCO 6) and LK 83 (MFO 8, BPO 43, CCO 32).
- Scoring: CAFA 5 scores only the terms of interest; `non_toi_terms.txt` lists the rest (3,633 of the 3,797 terms are
  obsolete in GO 2025-03-16). `--exclude-terms` takes a comma-separated list, so join the file:

```bash
R=data/releases_final/staging/cafa5-official-nklk
profuse evaluate $R/test_annotations.tsv predictions_MFO.csv \
  --go-obo $R/go-basic.obo --ia-file $R/IA.txt --propagate-mode fill --th-step 0.001 \
  --allow-orphans False --exclude-generic True --exclude-terms "$(paste -sd, $R/non_toi_terms.txt)" \
  --test-subset-manifest $R/test.csv --test-subset NK --test-subset LK
```

The `subset_NK/` and `subset_LK/` result folders then correspond to the official NK and LK evaluations (profuse
`fd86240` or later, which has the evaluation fix of PR #239); the official run is the `cafaeval` command of
[Section 9](#9-official-cafa-5-scoring-cafaeval). Check recorded with the release: scoring the profuse-cafa5 min10
DIAMOND baseline on this archive reproduces the official CAFA-evaluator-PK F_max, weighted F_max, S_min and weighted
S_min exactly in MFO, BPO and CCO, for NK and for LK.

*Unrestricted releases* (`data/releases_unrestricted/`). In the earlier releases (`data/releases/`) each variant's
test annotations were restricted to its training vocabulary, which removed rare test terms that no model with that
vocabulary can predict and inflated scores, more for min50 than for min10; the unrestricted releases replace each
variant's test split with the full benchmark test set. Train and validation files are copied unchanged from the
sources in the table, except that root GO terms were removed from the CAFA5 min10 `dataset.h5` export (step 1) to
match the other releases; its non-root counts (5,026,585 train and 57,003 val annotations) match the paper's dataset
table. The one new file is `IA.txt`, the IA of the paper (`data/benchmarks/cafa3/IA_computed.txt` for CAFA3,
`data/benchmarks/cafa5/IA.txt` for CAFA5), which `profuse benchmark run` picks up automatically. The CAFA3 test set is
that of profuse-cafa3 above.

- **CAFA5 test set:** 606 proteins (MFO / BPO / CCO = 466 / 493 / 475 by the file's aspect column) and 23,758
  annotations, the `data/benchmarks/profuse-cafa5` test annotations unchanged. The evaluator scores 460 / 489 / 475
  proteins, because 10 rows carry an aspect label that `go-basic.obo` places in another namespace.
- **ID fix.** The earlier `profuse-cafa5` export named 15 test proteins `X_1` in `test_sequences.fasta`, `test.txt`
  and `test.csv`, while `test_annotations.tsv` used `X` (these proteins are also in the validation split). Loaders
  dropped them, which is why `profuse-cafa5-l-min10` had only 446 / 474 / 461 test proteins. All files now use the
  original IDs.
- **`test.csv`** merges the LK/NK/structure columns of `data/benchmarks/profuse-cafa5/test.csv` with the `seq_*` flags
  of step 2 for all 606 proteins; none of the 16 proteins added there is below 30%, so `seq_30` has 60 proteins.
- **Loading note.** The 15 proteins are in both the validation split (annotations up to t1) and the test split
  (annotations gained between t1 and t2). The generic split loader (any dataset name other than `profuse-cafa5`) keeps
  all 1,610 validation and 606 test records; the registered `profuse-cafa5` loader keeps these proteins only in test,
  so validation has 1,595 records. Test sets are complete either way.
- **Checks recorded with the release.** Every release loads with all test proteins annotated and sequenced (3,328 /
  606), and train/val counts match the sources. `profuse benchmark run <release dir> <predictions>` with the bundled
  IA and OBO reproduced the unrestricted scores of CAFA3 min10 random MeanPoolMLP BPO (All and Low-hom.), CAFA5 min10
  C5 BPO and CAFA5 min50 BLASTp BPO (All and Low-hom.).

*Cut releases* (`data/releases_cut/`; the earlier evaluation protocol, not used by the reported scores). Each
release's test annotations are the full test set restricted to its training label space (the (term, aspect) pairs in
the parent's min10 or min50 training annotations); every other file equals the unrestricted release. The train/val
repartitions use their parent's label space; the unfiltered `profuse-cafa5` has no label-space cut and is not among
them.

| Archive | Label space | Test proteins | Test annotations |
| --- | --- | ---: | ---: |
| `profuse-cafa3-L-min10`, `_random_tv`, `_seqsim_s30_tv` | min10 | 3,328 | 73,400 |
| `profuse-cafa3-L-min50`, `_random_tv`, `_seqsim_s30_tv` | min50 | 3,328 | 70,545 |
| `profuse-cafa5-L-min10`, `_random_tv`, `_seqsim_s30_tv` | min10 | 605 | 23,454 |
| `profuse-cafa5-L-min50` | min50 | 605 | 22,463 |

CAFA3 keeps the 145 test rows with an empty aspect. One CAFA5 test protein has no term in either label space; it stays
in the test FASTA and metadata without test annotations. The CAFA3 min10/min50 and CAFA5 min50 cut test files equal
the files of `data/benchmarks/` exactly (the builder asserts this); CAFA5 min10 restores the 15 test proteins (744
annotations) that the earlier `profuse-cafa5-l-min10` test split lost.

### 2.2 Embeddings and the inference dataset

**ESM-1b residue embeddings (profuse-cafa5).** Residue shards, a memmap built from them, and the memmap trimmed to each
sequence's length (the store every residue model read):

```bash
# 1) residue shards -> data/embeddings/profuse-cafa5-esm1b-residue-all (manifest.json, shard_*.pt)
python -m profuse.embed_protein --config-name embed_residue dataset=profuse-cafa5 encoder=esm1b pooling=none \
  +embed_residue=profuse_cafa5_esm1b
# 2) shards -> memmap data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap (embeddings.npy + embeddings_index.json)
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='data/embeddings/profuse-cafa5-esm1b-residue-all/manifest.json', \
  out_dir='data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap', base_name='embeddings')"
# 3) trim each protein to its sequence length
python scripts/trim_residue_memmap.py --src-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap \
  --fasta data/benchmarks/profuse-cafa5/train_sequences.fasta --fasta data/benchmarks/profuse-cafa5/val_sequences.fasta \
  --fasta data/benchmarks/profuse-cafa5/test_sequences.fasta --missing stored \
  --out-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap
```

Steps 1-3 are reconstructed: the stores exist (the trimmed memmap is dated 2026-04-29), but the invocations were not
recorded. Applying step 3's rule to the stored indexes (FASTA lengths of the three files, stored length for ids not in
them) gives the paper's trimmed index: the same 142,888 proteins in the same order with the same lengths, except 13 of the 15 `<id>_1` entries (copies of proteins that are in two splits, renamed by the loader): the
paper's store trimmed them to the sequence length, this command keeps their stored length (1,022), because the
FASTA files above have no `<id>_1` records.

**Protein-level ESM-1b (residue means).** MeanPoolMLP and LatentFusion read per-protein means over the trimmed
residue memmap. The reported models did not read the pooled output of `profuse.embed_protein` (`pooling=mean`), which
averaged over padded batches before `1c023ca`.

```bash
# profuse-cafa5: means over the trimmed memmap; ids, order and manifest of data/embeddings/profuse-cafa5-esm1b-all;
# 69 proteins missing from the memmap are embedded with live ESM-1b (GPU)
python experiments/scripts/paper/build_cafa5_residuemean_store.py data/embeddings/profuse-cafa5-esm1b-all-residuemean
# CAFA3: live ESM-1b for every protein of data/embeddings/cafa3-esm1b-all (no CAFA3 residue store), GPU
python experiments/scripts/paper/build_cafa3_residuemean_store.py data/embeddings/cafa3-esm1b-all-residuemean
```

Both need the earlier protein-level store (`data/embeddings/profuse-cafa5-esm1b-all`, `cafa3-esm1b-all`) for the
protein ids and their order, as in the paper's builds.

**GO-term embeddings.** anc2vec: `data/embeddings/profuse-cafa5-anc2vec-go` (256-d, 43,248 terms of the CAFA 5
`go-basic.obo`; `scripts/build_anc2vec_embeddings.py`). SBERT: `data/embeddings/profuse-cafa5-sbert-go` (768-d,
`pritamdeka/S-BioBert-snli-multinli-stsb`, 43,248 terms; `scripts/build_sbert_embeddings.py --go-obo
data/benchmarks/cafa5/go-basic.obo --output-dir data/embeddings/profuse-cafa5-sbert-go`). The invocations that built
the two stores were not recorded; their manifests give the model and OBO.

**PDBch ESM-1b residues.** From [pdbch.md](pdbch.md) (Section 1); shards from
`experiments/scripts/embed_pdbch_esm1b.sh`, memmap as `outputs/deepfri_pdbch_seeds/build_memmap.py`:

```bash
E=data/embeddings/pdb_esm1b
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
cp $E/memmap/embeddings_index.json $E/memmap/embeddings_index.filekey.json      # keep the file-keyed index
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"
```

The re-keying applied to the stored file-keyed index gives the stored uid-keyed index (36,633 chains; the stored file
also carries a `note` field). The invocation that wrote the shards (2026-02-24) was not recorded.

**Inference dataset.** The loader renames a protein that is in both validation and test to `<id>_1`. Predictions are
made on a test-only copy of `data/benchmarks/profuse-cafa5` with the original IDs:

```bash
python experiments/scripts/paper/make_infer_dataset.py data/benchmarks/profuse-cafa5 data/infer/profuse-cafa5-test
```

(the paper's copy is `outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test`; this script rebuilds it byte for byte).

## 3. Training

Shared variables (one aspect and one seed per run; the paper trains BPO, CCO and MFO with seeds 1-5 unless noted):

```bash
A=BPO; a=bpo                                   # aspect: BPO | CCO | MFO, and in lower case
S=1                                            # seed
B=data/benchmarks
OBO=$B/cafa5/go-basic.obo
RES=data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap   # ESM-1b residue memmap
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean                  # ESM-1b residue means
MIN10="dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5-l-min10 dataset.format=null \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A test=false"
HID='[1024,512]'; DROP=0.2                     # MLP head for BPO; CCO and MFO: HID='[512,512]'; DROP=0.1
L=1                                            # CrossAttnFusion decoder layers: 1 for BPO, 2 for CCO and MFO
```

Runs write to `models/<dataset_name>/<ASPECT>/<exp_name>/` (checkpoint `checkpoints/best_model.ckpt`, label map
`go_terms_to_ids.json`). Defaults not overridden below (`profuse/conf/train.yaml`): AdamW, lr 1e-3, weight decay 0,
BCE, no LR scheduler, at most 10 epochs, early stopping on the validation loss with patience 10, best-`val_loss`
checkpoint. The `$RES` and `$MEAN` paths can point to a local copy of the stores (the runs read an NVMe copy of `$RES`).

### 3.1 ProteinCNN (One-hot and ESM)

Source: `outputs/proteincnn_seeds/job.sh`; run overrides of `models/profuse-cafa5-l-min10/<A>/proteincnn_*_seed<N>`.
Batch 16, at most 10 epochs, linear head over the 8,192-d CNN features (512 filters per kernel size, kernels up to 129).

```bash
# One-hot
python -m profuse.train model=deepgoplus $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
  seed=$S exp_name=proteincnn_onehot_min10_${a}_seed$S
# ESM: ESM-1b residues read in the dataloader workers
python -m profuse.train model=deepgoplus_w_esm1b +dataset.featurize_in_dataloader=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
  seed=$S exp_name=proteincnn_esm_min10_${a}_seed$S
```

Early stopping: runs started after 2026-10-26 13:30 added `callbacks.early_stopping.patience=3` (on min10: ProteinCNN
(ESM) BPO seeds 1-5 and CCO seeds 2-5); the others used the default 10. In the 25 runs that finished with patience 10,
the validation loss was lowest at epoch 3-5 and rose every epoch after, so patience 3 would have kept the same
checkpoint (`job.sh`).

### 3.2 MeanPoolMLP (ESM)

Source: overrides of `models/profuse-cafa5-l-min10/<A>/esm1b_mlp_common_mlp_{large,deep}_ref_d5o5_min10[_seed<N>]_<a>_clean`;
`outputs/esm_mlp_clean/run_clean.py`. Head `$HID`/`$DROP` per aspect, batch 128, at most 50 epochs.

```bash
python -m profuse.train model=esm_precomputed_preset $MIN10 dataset.dataset_name=null \
  dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A \
  model.featuriser.precomputed_cfg.manifest_path=$MEAN/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN model.featuriser.precomputed_cfg.local_dir=$MEAN \
  model.head.hidden_dims=$HID model.head.dropout=$DROP trainer.max_epochs=50 trainer.accelerator=auto \
  seed=$S exp_name=meanpoolmlp_min10_${a}_seed$S hydra.run.dir=models/profuse-cafa5-l-min10/$A/meanpoolmlp_min10_${a}_seed$S
```

The paper's five MeanPoolMLP runs are seeds 1-4 and one run without `seed=` (`seed: null`, reported as seed 0).

### 3.3 AttnPoolMLP, shared recipe (ESM1b-MLP head and optimiser)

Source: `outputs/pool_recipe_2x2/run.py` (cell `attn_mlprecipe`); overrides of `poolx_attn_mlprecipe_<a>_seed<N>`.
BCE, AdamW lr 1e-3, weight decay 0, batch 128, at most 50 epochs, patience 10; head `$HID`/`$DROP` per aspect.

```bash
python -m profuse.train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES model.heads.hidden_dims=$HID model.heads.dropout=$DROP \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  dataset.batch_size=128 trainer.max_epochs=50 callbacks.early_stopping.patience=10 \
  seed=$S exp_name=attnpoolmlp_shared_${a}_seed$S
```

The hierarchy max constraint (MCM, `hierarchy_constraint/max.yaml`) stays in the model, so the validation loss is
computed with it; the reported predictions are made without it (`inference.apply_hierarchy_constraint=false`).

### 3.4 AttnPoolMLP, SPROF-GO recipe (BCE and MCLoss)

Source: `outputs/sprof_go_esm1b/bce/train_one.sh` (BCE) and `outputs/sprof_go_esm1b/v2_random/train_one.sh` (MCLoss).
Head [2048], dropout 0.1 (config defaults); Adam lr 2e-4, betas (0.9, 0.99), weight decay 1e-5, batch 16, at most 20
epochs, patience 4.

```bash
python -m profuse.train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=2e-4 optimizer.optimizer.weight_decay=1e-5 \
  '+optimizer.optimizer.betas=[0.9,0.99]' trainer.max_epochs=20 callbacks.early_stopping.patience=4 \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES seed=$S exp_name=attnpoolmlp_sprofgo_bce_${a}_seed$S
# MCLoss: the same command with objective=mcloss (exp_name e.g. attnpoolmlp_sprofgo_mcloss_${a}_seed$S)
```

BCE models are predicted with MCM off and with MCM on (`inference.apply_hierarchy_constraint=false|true`); MCLoss
models with MCM on (the default).

### 3.5 CrossAttnFusion, shared recipe (anc2vec)

Source: `outputs/pool_recipe_2x2/run.py` (cell `ca_mlprecipe`); overrides of `poolx_ca_mlprecipe_<a>_seed<N>`.
Decoder layers `$L` (1 for BPO, 2 for CCO and MFO), bf16 mixed precision, AdamW lr 1e-3, weight decay 0, batch 128, at
most 50 epochs, patience 10.

```bash
python -m profuse.train model=cross_attn_fusion_esm1b_anc2vec model.fusion.num_layers=$L objective=bce $MIN10 \
  dataset.dataset_name=profuse-cafa5-l-min10 dataset.num_workers=2 +dataset.featurize_in_dataloader=true \
  dataset.shuffle_train=true +trainer.precision=bf16-mixed model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  trainer.max_epochs=50 callbacks.early_stopping.patience=10 dataset.batch_size=128 \
  seed=$S exp_name=crossattnfusion_shared_${a}_seed$S
```

### 3.6 CrossAttnFusion, PFresGO-derived recipe (anc2vec, SBERT, Index)

Source: `outputs/pfresgo_esm1b/train_one.sh` and the overrides of `pfresgo_esm1b[_sbert|_index]_<a>_seed<N>`
(`model=pfresgo_esm1b_*` at run time; the same configs are `cross_attn_fusion_esm1b_*` here). Adam lr 1e-4, betas
(0.95, 0.95), weight decay 0, batch 16, at most 20 epochs, patience 5, bf16 mixed precision. The batch 32 / 100 epochs
in the config header are not the reported runs.

```bash
G=anc2vec                                      # anc2vec | sbert | index
python -m profuse.train model=cross_attn_fusion_esm1b_$G model.fusion.num_layers=$L objective=bce $MIN10 \
  dataset.dataset_name=profuse-cafa5-l-min10 dataset.batch_size=16 dataset.num_workers=4 \
  +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=1e-4 optimizer.optimizer.weight_decay=0.0 \
  '+optimizer.optimizer.betas=[0.95,0.95]' trainer.max_epochs=20 callbacks.early_stopping.patience=5 \
  +trainer.precision=bf16-mixed model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  seed=$S exp_name=crossattnfusion_pfresgo_${G}_${a}_seed$S
```

### 3.7 LatentFusion (anc2vec, SBERT, Index)

Configs added on this branch: `model=latent_fusion_esm1b_{anc2vec,sbert,index}` (with
`fusion/latent_fusion_esm1b.yaml` and `prediction_head/classwise_refine.yaml`). They reproduce the architecture of the
reported runs: protein (1280-d residue mean) and GO-term embeddings, each through LayerNorm and an MLP with hidden layer
[1024] into a 512-d latent space; cosine score with a learnable logit scale (initial 3.0) and a per-term bias; fusion
dropout 0.1; classwise refine head C -> [512] -> C with dropout 0.1. The committed `protein_go_fusion_*` configs
(hidden [512], latent 256, dot product) are not the reported architecture. "Index" is a learnt 256-d embedding per
term (`SimpleGOEncoder`; "precomputed" in the run names).

Source: the published run configs `experiments/s13_new_methods/latentfusion/configs/go_protein_go_fusion_*_bce_<a>.yaml`
and `latentfusion/run_clean.py` (branch `experiments/s13-new-methods`). BCE, AdamW lr 1e-3, weight decay 0, batch 128,
at most 50 epochs, patience 10, gradient-norm clipping at 0.1.

```bash
G=anc2vec                                      # anc2vec | sbert | index
python -m profuse.train model=latent_fusion_esm1b_$G objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=128 dataset.num_workers=4 trainer.max_epochs=50 trainer.accelerator=auto \
  +trainer.gradient_clip_val=0.1 +trainer.gradient_clip_algorithm=norm \
  seed=$S exp_name=latentfusion_${G}_${a}_seed$S
```

Composed with `--cfg job`, the `model` section equals that of the run configs except the protein store path, which
`run_clean.py` overrode to `$MEAN` as the config does. The runs' dataset section also carried `loader_profile:
standard` with pinned, persistent workers and `support_threshold: 10`; these change neither the label space (11,070 /
1,482 / 2,482 terms for BPO / CCO / MFO in both) nor the model.

### 3.8 MeanPoolMLP on CAFA3 (min10, min50 and the repartitions)

Source: overrides of the `*_clean` runs listed in `outputs/esm_mlp_clean/index_clean.csv`. CAFA3 residue-mean store:

```bash
MEAN3=data/embeddings/cafa3-esm1b-all-residuemean
STORE3="model.featuriser.precomputed_cfg.manifest_path=$MEAN3/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN3 model.featuriser.precomputed_cfg.local_dir=$MEAN3"
# CAFA3 min10, original split (no validation split: the datamodule holds out a random 10%, random_state 42)
python -m profuse.train model=esm_precomputed_preset dataset=cafa3 dataset.source=$B/profuse-cafa3-l-min10 \
  dataset.format=null dataset.dataset_name=null dataset.download_if_missing=false dataset.go_obo_path=$B/cafa3/go.obo \
  dataset.aspect=$A dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A $STORE3 \
  model.head.hidden_dims=[512,512] model.head.dropout=0.1 trainer.max_epochs=50 trainer.accelerator=auto test=false \
  seed=$S exp_name=meanpoolmlp_cafa3_min10_${a}_seed$S \
  hydra.run.dir=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S
# repartitions: SPLIT = profuse-cafa3-l-min10_random_tv | profuse-cafa3-l-min10_seqsim_s30_tv (head [512,512])
#               or profuse-cafa3-l-min50_random_tv | profuse-cafa3-l-min50_seqsim_s30_tv (head [512])
SPLIT=profuse-cafa3-l-min10_random_tv; HID3='[512,512]'
python -m profuse.train model=esm_precomputed_preset dataset=cafa3 dataset.source=$B/$SPLIT dataset.format=null \
  dataset.dataset_name=$SPLIT dataset.download_if_missing=false dataset.go_obo_path=$B/$SPLIT/go.obo \
  dataset.aspect=$A model.aspect=$A $STORE3 model.head.hidden_dims=$HID3 model.head.dropout=0.1 \
  trainer.max_epochs=50 test=false seed=$S exp_name=meanpoolmlp_${SPLIT}_${a}_seed$S
```

The repartition runs keep the dataset default batch size (16). Each CAFA3 configuration has five runs: seeds 1-4 and
one without `seed=` (seed 0). The paper has no MeanPoolMLP run on the original CAFA3 min50 split.

#### C3 → C5 transfer (main-text Table 1)

The "C3 → C5 (no retraining)" rows of Table 1 apply the CAFA3 min10 MeanPoolMLP models of this section to the
profuse-cafa5 test set and score them like every profuse-cafa5 model: final test set, CAFA 5 GO release (2023-01-01)
and the release's `IA.txt`. Sources: `outputs/esm_mlp_clean/run_clean.py` (method `esm_mlp_deep_cafa3model`; the
commands are line 1 of `logs/<run>.infer.log` and of `scores/profuse-cafa5-min10/esm_mlp_deep_cafa3model/<seed>/<A>/eval.log`),
which replays condition `d3o3_to_d5o5_min10` of `experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh`
(`experiments/cafa3_cafa5_drift.md`) on the clean residue-mean stores; table generator
`profuse-oup/experiments/v7/make_v7.py` (`tab_benchmark`, reading `v4/results_long_esm_clean_v4.csv`, which
`v4/collect_v4.py` collects from those score directories). The drift script itself read the padded-mean stores and
scored the earlier min10 test split; its numbers are not the reported ones.

- **Models.** The transfer runs are `models/profuse-cafa3-l-min10/<A>/esm1b_mlp_common_mlp_deep_d3o3_to_d5o5_min10[_seed<N>]_<a>_clean`,
  trained with exactly the overrides of the min10 command above under a second run name. For seeds 1-4 their
  checkpoints equal those of the C3 → C3 runs (`..._ref_d3o3_min10_seed<N>_<a>_clean`) tensor for tensor, so the
  C3 → C5 rows use this section's models; the two unseeded runs (seed 0) differ.
- **Label-space mismatch.** The models predict their own CAFA3 min10 terms (BPO / CCO / MFO = 8,819 / 1,123 / 1,807),
  not the test set's. `inference.enforce_label_space_match=false` turns the guard into a warning, and inference then
  predicts in the model's label space (`fbcfba8`, #241). The model reads the profuse-cafa5 residue-mean store through
  a patched copy of its config (`retarget_store.py`; the checkpoint is a symlink, the run is not changed). At scoring,
  the evaluator maps the model terms that are alternative IDs in GO 2023-01-01 to their primary IDs (BPO / CCO / MFO
  290 / 39 / 109 terms) and skips the obsolete ones (211 / 87 / 38). Test terms outside the model's label space get no
  score: the model's terms cover 95.8 / 86.0 / 85.0% of the final test annotations.

```bash
RUN3=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S       # a CAFA3 min10 run of this section
EXP=meanpoolmlp_cafa3_min10_to_cafa5_${a}_seed$S
X=outputs/c3_to_c5/$A/$EXP                                                      # patched config and checkpoint link
python experiments/scripts/paper/retarget_store.py --model-dir $RUN3/checkpoints --store $MEAN --out $X
python -m profuse.inference inference.model_source=local inference.model_dir=$X \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$B/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

Then score `$PRED=predictions/$EXP/predictions_$A.csv` with the profuse-cafa5 command of
[Section 5](#5-evaluation). Table 1 reports the `All` view, mean ± standard deviation over the five seeds of F_max,w
and AUPR_w. Its other MeanPoolMLP rows are this section's runs on CAFA3 (C3 → C3; CAFA3 inference of Section 4,
CAFA3 scoring of Section 5) and the Section 3.2 runs (C5 → C5).

Validated: `retarget_store.py` writes the paper's patched configs byte for byte (BPO and MFO seed 1,
`outputs/esm_mlp_clean/runtime_model_configs/<run>/config.yaml`). Re-scoring the 15 stored C3 → C5 prediction files
(three aspects, five seeds) with the Section 5 command reproduces every value of their stored `metrics_best.csv` in
All, `seq_30`, NK and LK (max |diff| 0), and Table 1: F_max,w BPO .317 ± .005, CCO .558 ± .007, MFO .523 ± .010;
AUPR_w .232 ± .003, .535 ± .011, .442 ± .004. The two commands above, run on the CPU for seed 1 of BPO and MFO from
the transfer checkpoints, give the stored prediction files' rows (4,312,491 and 831,220; same protein-term pairs,
max |diff| 4.5e-7 and 5.4e-7, CPU instead of GPU), and scoring them reproduces the stored metrics exactly (F_max,w
.3127 and .5125).

### 3.9 StructGNN (One-hot, ESM) on PDBch

Configs added on this branch: `model=structgnn` and `model=structgnn_esm`, i.e. `deepfri` / `deepfri_esm` with the
10 A C-alpha contact map (`edge_types: [eps_10.0]`) that the reported runs used (the committed `deepfri*.yaml` use
k-NN edges). This branch also takes labels from the record instead of a cached graph (`StructureDataset`, cherry-picked
from `96be272`): without it, graphs cached for one aspect keep that aspect's labels when reused for another.

Source: overrides of `models/pdbch/<A>/deepfri_{struct,esm1b}_eps10_pdbch_<a>_s<N>` and
`outputs/deepfri_pdbch_seeds/train_job.sh`. GAT with three layers, AdamW lr 1e-3 for all aspects, weight decay 0,
BCE, batch 32, at most 100 epochs, patience 10, seeds 1-5; PDBch labels are not propagated (no `go-basic.obo` next to
the data). The PDBch workflow (ESM-1b memmap, the 30 runs, Foldseek, scoring in Section 5) is [pdbch.md](pdbch.md);
`SEED=$S ASPECTS=$A bash experiments/scripts/structgnn/run_structgnn_<onehot|esm>_pdbch.sh --skip-benchmark` runs the
commands below (`--dry-run` prints them).

```bash
PDBCH=data/benchmarks_dep/PDBch
NC=""; [[ $A == BPO ]] && NC=dataset.num_classes=1943; [[ $A == CCO ]] && NC=dataset.num_classes=320
EXP=structgnn_onehot_pdbch_s${S}_$a
python -m profuse.train model=structgnn dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_onehot \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
# ESM: residue memmap data/embeddings/pdb_esm1b/memmap (Section 2), read in 8 dataloader workers
EXP=structgnn_esm_pdbch_s${S}_$a
python -m profuse.train model=structgnn_esm dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  +dataset.featurize_in_dataloader=true dataset.num_workers=8 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_esm \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
```

With the default `test=true`, training ends by writing the test predictions to `output_dir`. The runs built the
contact graphs for each aspect before training (`outputs/deepfri_pdbch_seeds/prebuild_graphs.py`, not in the
repository), so that concurrent runs did not write the same cached graph; running one job per aspect alone first does
the same. Each command composes (`--cfg job`) to the `model`, `optimizer`, `objective`, `trainer`, `callbacks`,
`dataset` and `seed` sections of the reported seed-1 run of each aspect, paths, names and `source_tag` aside.

### 3.10 ProteinCNN on CAFA3 min50 (DeepGOCNN comparison)

Source: `experiments/deepgocnn_comparison/run_proteincnn.sh` (main checkout, untracked) and the overrides of
`models/profuse-cafa3-l-min50/<A>/proteincnn_rerun_min50_<a>_seed<N>`. Batch 128, at most 20 epochs, defaults
otherwise; validation is a random 10% of each aspect's training proteins (the loader's split, seed 42). Seeds 0, 1, 2.

```bash
python -m profuse.train model=deepgoplus dataset=cafa3 dataset.source=$B/profuse-cafa3-l-min50 \
  dataset.format=split_proteins dataset.dataset_name=profuse-cafa3-l-min50 dataset.download_if_missing=false \
  dataset.go_obo_path=go.obo dataset.aspect=$A dataset.num_classes=null trainer.max_epochs=20 dataset.batch_size=128 \
  exp_name=proteincnn_cafa3_min50_${a}_seed$S output_dir=predictions/proteincnn_cafa3_min50_${a}_seed$S seed=$S
```

(`go.obo` resolves inside `dataset.source`.) Predictions for all 3,328 CAFA3 test proteins: [Section 4](#4-inference).

## 4. Inference

Source: `outputs/proteincnn_seeds/job.sh`, `outputs/pool_recipe_2x2/run.py`. One aspect of one trained run on the full
profuse-cafa5 test set (`data/infer/profuse-cafa5-test`, Section 2):

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a run directory of Section 3
RUN=models/profuse-cafa5-l-min10/$A/$EXP
TEST=data/infer/profuse-cafa5-test
python -m profuse.inference inference.model_source=local inference.model_dir=$RUN/checkpoints \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$TEST +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

- AttnPoolMLP, shared recipe and SPROF-GO BCE without MCM: add `inference.apply_hierarchy_constraint=false`.
- The output CSV (`protein_id,go_term_id,score`) gets a `<name>.go_terms_to_ids.json` sidecar with the model's label
  map; +LD reads it.
- MeanPoolMLP predicted from `+inference.dataset.source=$B/profuse-cafa5` (same test proteins and IDs); LatentFusion
  and the PFresGO-recipe CrossAttnFusion predicted the min10 test split, and the 15 proteins that are also in the
  validation split were predicted afterwards and added (`patch_predictions.py`). Predicting on `$TEST` gives all
  proteins at once.
- CAFA3 MeanPoolMLP: `+inference.dataset.source=data/releases_unrestricted/staging/<release>` (e.g.
  `profuse-cafa3-L-min10_random_tv`) and `+inference.dataset.go_obo_path=$B/cafa3/go.obo`.
- ProteinCNN on CAFA3 min50 (all 3,328 test proteins; `inference.source=fasta` fails on this code, see
  [Not reproducible or not found](#not-reproducible-or-not-found)):

```bash
RUN=models/profuse-cafa3-l-min50/$A/proteincnn_cafa3_min50_${a}_seed$S
python experiments/scripts/paper/predict_fasta.py --run-dir $RUN --model-filename checkpoints/best_model.ckpt \
  --label-map $RUN/go_terms_to_ids.json --fasta $B/profuse-cafa3-l-min50/test_sequences.fasta \
  --out-csv predictions/proteincnn_cafa3_min50_${a}_seed$S/full/predictions_$A.csv
```

## 5. Evaluation

Source: line 1 of `outputs/paper_final/scores_final/**/eval.log` and `outputs/paper_final/score_all.py`. Roots
excluded, orphans not allowed, threshold step 0.001, propagation `fill` and CAFA normalisation (CLI defaults).

**Subset manifests.** From the release's `test.csv` (`outputs/paper_final/prep_scoring.py`; byte-identical to the
paper's `cafa5_final_manifest.csv`):

```bash
FIN=data/releases_final/staging
UNR=data/releases_unrestricted/staging
mkdir -p data/scoring
python - <<'EOF'
import pandas as pd
FIN, UNR = "data/releases_final/staging", "data/releases_unrestricted/staging"
m = pd.read_csv(f"{FIN}/profuse-cafa5/test.csv")
m["NK"] = m[["NK_easy", "NK_hard", "NK_intermediate", "NK_remote"]].astype(bool).any(axis=1)
m["LK"] = m["LK"].astype(bool)
m[["uid", "seq_30", "NK", "LK"]].to_csv("data/scoring/cafa5_final_manifest.csv", index=False)
c3 = pd.read_csv(f"{UNR}/profuse-cafa3-L-min10/test.csv")
c3[["uid", "seq_30"]].to_csv("data/scoring/cafa3_manifest.csv", index=False)
EOF
```

**profuse-cafa5** (final test set; views All, Low-hom. = `seq_30`, NK, LK), per aspect prediction file `$PRED`:

```bash
PRED=predictions/$EXP/predictions_$A.csv
profuse evaluate $FIN/profuse-cafa5/test_annotations.tsv $PRED --go-obo $OBO --ia-file $FIN/profuse-cafa5/IA.txt \
  --test-subset-manifest data/scoring/cafa5_final_manifest.csv --test-subset seq_30 --test-subset NK --test-subset LK \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

Metrics are in `results/$EXP/$A/{All,subset_seq_30,subset_NK,subset_LK}/metrics_best.csv`.

**CAFA3** (unrestricted test set of all CAFA3 configurations; views All and `seq_30`):

```bash
profuse evaluate $UNR/profuse-cafa3-L-min10/test_annotations.tsv $PRED --go-obo $B/cafa3/go.obo \
  --ia-file $B/cafa3/IA_computed.txt --test-subset-manifest data/scoring/cafa3_manifest.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

**AUPR_t term bins** (profuse-cafa5 runs of the term-bin tables): the final test set restricted to the min10 training
terms, with term filters by training frequency, IA and depth (the `term_filters` of `outputs/auprt_exact/jobs.tsv`,
one value for all runs):

```bash
TERM_FILTERS='frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max'
python - <<'EOF'
import pandas as pd
FIN = "data/releases_final/staging"
test = pd.read_csv(f"{FIN}/profuse-cafa5/test_annotations.tsv", sep="\t", keep_default_na=False)
voc = pd.read_csv(f"{FIN}/profuse-cafa5-L-min10/train_annotations.tsv", sep="\t",
                  keep_default_na=False)[["term", "aspect"]].drop_duplicates()
test.merge(voc, on=["term", "aspect"]).to_csv("data/scoring/cafa5_final_test_min10cut.tsv", sep="\t", index=False)
EOF
profuse evaluate data/scoring/cafa5_final_test_min10cut.tsv $PRED --go-obo $OBO --ia-file $FIN/profuse-cafa5/IA.txt \
  --train-annotations $FIN/profuse-cafa5-L-min10/train_annotations.tsv --term-filters "$TERM_FILTERS" \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results_termbins/$EXP/$A
```

**PDBch** (`outputs/deepfri_pdbch_seeds/score_all.py`, `subset_jobs.py`, `subset_jobs_tm50.py`): GO 2019-11-01
(`go-basic.obo` of that release), IA from the propagated PDBch training annotations, every test chain counted (a chain
without predictions scores zero); views All, `seq_30` (sequence identity < 30% to training, 1,717 chains) and
`struct_tm50` (best Foldseek TM-score to training < 0.5, 667 chains).

*Scoring inputs.* `experiments/scripts/paper/build_pdbch_scoring.py` ports the paper's builders
(`outputs/deepfri_pdbch_seeds/prep_scoring.py`, `struct_novelty/run_k300.sh`, `make_novelty_subset.py`; main checkout,
not in the repository):

```bash
PDBCH=data/benchmarks_dep/PDBch
GO19=data/raw/go/2019-11-01/go-basic.obo      # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
P=pdbch_scoring
python experiments/scripts/paper/build_pdbch_scoring.py inputs --pdbch $PDBCH --go-obo $GO19 --out $P
python experiments/scripts/paper/build_pdbch_scoring.py novelty --pdbch $PDBCH --out $P --foldseek foldseek   # CPU, ~5 min
```

- `inputs` writes the test and training ground truth from the unpropagated DeepFRI annotations (`nrPDB-GO_annot.tsv`;
  the evaluator propagates): `test_annotations.tsv` (3,416 chains of `nrPDB-GO_test.txt`) and `train_annotations.tsv`
  (29,902 chains); `IA_pdbch_train.txt` (IA of the propagated training annotations, is_a and part_of, 44,650 terms);
  `test_manifest.csv` with `seq_30` (the `<30%` column of `nrPDB-GO_test.csv`); and `test_annotations_seq_30.tsv`.
- `novelty` links the structures as `<uid>.pdb` (29,898 training and 3,415 test chains; 4 and 1 have no structure
  file), searches test against training with the Foldseek baseline's settings (`createdb`, then `easy-search -s 9.5
  --max-seqs 310 -e 1e-3`, output `query,target,pident,alntmscore,qtmscore,ttmscore,evalue`), and marks
  `struct_tm50` = best `qtmscore` (TM-score normalised by the test chain) < 0.5, a chain with a structure but no hit
  counting as novel (421 chains) and the chain without a structure (`5jm5_A`) left out. It adds the column to
  `test_manifest.csv` and writes `test_annotations_struct_tm50.tsv`.

*Scoring*, per prediction file `$PRED` of Section 3.9 or of Foldseek (Section 6): All and `seq_30` in one run,
`struct_tm50` as a separate run on its subset ground truth (as in the paper):

```bash
profuse evaluate $P/test_annotations.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --test-subset-manifest $P/test_manifest.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/pdbch/$EXP/$A
profuse evaluate $P/test_annotations_struct_tm50.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 \
  --save-dir results/pdbch/$EXP/$A/subset_struct_tm50
```

Metrics: `results/pdbch/$EXP/$A/{All,subset_seq_30}/metrics_best.csv` and
`results/pdbch/$EXP/$A/subset_struct_tm50/metrics_best.csv`. A separate run on a subset's ground truth gives the same
numbers as the subset view of the full run (checked by the paper's `subset_jobs.py`); for BPO, where one view takes
1.5-2 h on one core, the paper's `seq_30` scores of StructGNN (ESM) and of both Foldseek schemes come from separate
runs on `$P/test_annotations_seq_30.tsv` (same options as the `struct_tm50` run). The paper's runs also scored an
older subset (`struct_40`: best Foldseek hit *sequence identity* < 40%), which is not reported and not built here.
The table takes F_max,w, AUPR_w and AUPR_t (`aupr_term_macro`), mean and sample SD over the five seeds
(`score_all.py collect`; `profuse-oup/experiments/v6/structure_v6.py`).

## 6. Alignment baselines

Database: the training split of the aspect in `data/benchmarks/profuse-cafa5`; transfer scores weight each hit's terms
by bit score x identity (`bitscore_identity`, the config default). The paper's settings differ from the config defaults
(`baseline/blast.yaml`: k=500, e-value 10; `diamond.yaml`: k=25), so they are given explicitly. Source:
`outputs/cafa5_nklk/align_baselines.sh`.

```bash
BASE=diamond                                   # diamond | blast | mmseqs2
case $BASE in
  diamond) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;
  blast)   SET="baseline.k=300 baseline.e_value=0.001" ;;
  mmseqs2) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;   # = mmseqs2.yaml defaults (-s 5.7)
esac
W=baselines/$BASE/$A
python -m profuse.baseline mode=train_eval baseline=$BASE $SET dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 \
  dataset.format=null dataset.dataset_name=profuse-cafa5 dataset.download_if_missing=false dataset.go_obo_path=$OBO \
  dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W output_dir=$W/test_pred
```

The output is `$W/test_pred/predictions_<A>_<baseline>.csv` over all terms. The reported min10 baseline files are
restricted to the min10 label space of the models (`make_cafaeval_inputs.py --label-map`, Section 9, does the same).
**Caveat:** the reported scores come from stored files (`predictions-new/profuse-cafa5/{blastknn,diamond,mmseqs2}_s10/`)
whose producing command was not recorded. These settings reproduce them closely, not exactly: DIAMOND CCO 13 missing
and 422 extra rows of 31,473; BLASTp CCO 5 missing and 434 extra rows of 37,147 (F_max,w .552 vs .551).

**Foldseek on PDBch** (`outputs/deepfri_pdbch_seeds/run_foldseek.sh`), scoring scheme `tm_score` or
`bitscore_identity`; `bash experiments/scripts/foldseek/run_foldseek_pdbch.sh $SCHEME` runs it for every aspect
([pdbch.md](pdbch.md), Section 3):

```bash
SCHEME=bitscore_identity; EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=data/benchmarks_dep/PDBch \
  dataset.aspect=$A exp_name=$EXP baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 \
  baseline.foldseek_sensitivity=9.5 baseline.structure_suffix=.pdb baseline.similarity_metric=pident \
  baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  output_dir=predictions/pdbch/foldseek_$SCHEME
```

## 7. Homology combinations (+WS, +LD)

Each seed's stored test predictions are combined and scored separately. Both combinations use the DIAMOND search of
the DIAMOND baseline (training proteins of the aspect as reference, sensitive, k=300, e-value 1e-3).

Both run as ensembles of stored prediction files with `python -m profuse.ensemble`: +WS with
`ensemble_combiner=deepgoplus`, +LD with the `LabelDiffusionCombiner` of `ensemble_combiner=sprofgo` (from
`feat/sprofgo-combiner-aligner`, merged into this branch; see also `docs/source/tutorials/homology_combinations.md`).
The DIAMOND baseline of Section 6 provides both: its predictions are the +WS member, and its `work_dir` (training
proteins, `database.dmnd` and `train_records.pkl`) is the +LD reference.

```bash
DMD=baselines/diamond/$A                                     # work_dir of the DIAMOND baseline (Section 6)
PRIOR=predictions/$EXP/predictions_$A.csv                     # model predictions (Section 4)
LMAP=${PRIOR%.csv}.go_terms_to_ids.json                       # their label map (sidecar written by inference)
DATA="dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu"
```

`profuse.ensemble` does not overwrite an existing output: if `predictions_<A>_<exp_name>.csv` exists, it writes
`..._1.csv`. Use a fresh `output_dir` per run.

**+WS** (DeepGOPlus weighted sum, `alpha * DIAMOND + (1 - alpha) * model`, alpha BPO 0.59 / CCO 0.46 / MFO 0.55;
members config `ensemble_members/homology_ws.yaml`), in the label space of the model:

```bash
python -m profuse.ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DMD/test_pred/predictions_${A}_diamond.csv \
  ensemble_members.members.1.filepath=$PRIOR \
  +ensemble_combiner.label_space._target_=profuse.models.ensemble.base.GlobalFixedLabelSpace \
  +ensemble_combiner.label_space.label_map=$LMAP $DATA exp_name=ws_$EXP output_dir=combined/ws/$EXP
```

The paper's DIAMOND member was the baseline restricted to the min10 label space (`diamond_s10`, Section 6), so its
+WS covers the model's terms only; the fixed label space does the same with the unrestricted baseline. Without it the
combiner takes the union of both members' terms (for CCO, 1,246 more rows; AUPR_w .592 instead of .587).

**+LD** (SPROF-GO label diffusion with the model scores as prior, identity cutoff 0.1, lambda 1, in the model's label
space; members config `ensemble_members/homology_ld.yaml`). The `sprofgo` defaults are SPROF-GO's own search (k=25,
very-sensitive); the paper's +LD uses the DIAMOND baseline's search, set below. The diffusion is transductive over the
queries of a batch, and the paper diffused all test proteins of an aspect in one batch: with dataset input
`dataset.batch_size` sets the batch (`inference.batch_size` applies only to `inference.source=fasta`). With the default
batch of 16 the scores differ (for CCO, NK F_max,w .590 instead of .583).

```bash
LD="ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000"
python -m profuse.ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=$PRIOR $LD $DATA \
  exp_name=ld_$EXP output_dir=combined/ld/$EXP
```

The paper diffused the min10 test proteins of the aspect (BPO 489, CCO 475, MFO 460), this command the test split of
`profuse-cafa5` (BPO 493, CCO 475, MFO 466), so the BPO and MFO graphs hold 4 and 6 more queries.

**Zero-prior LD** (homology only): an empty prediction file as the member, in the label space of a model. The paper
used the min10 label map of ProteinCNN (ESM) seed 1, so its zero-prior scores cover the model's terms only:

```bash
printf 'protein_id,go_term_id,score\n' > empty_prior.csv
LMAP=predictions/proteincnn_esm_min10_${a}_seed1/predictions_$A.go_terms_to_ids.json
python -m profuse.ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=empty_prior.csv \
  ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000 $DATA exp_name=ld_zero_prior output_dir=combined/ld_zero_prior
```

**Equivalent route without the ensemble component.** The label-diffusion baseline with a prior file runs the same
diffusion over all test proteins of the aspect (its reference is built in `baseline.work_dir`; for zero-prior LD pass
`empty_prior.csv` and `baseline.prior_label_map=$LMAP`):

```bash
python -m profuse.baseline mode=train_eval baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.include_val_in_reference=false baseline.identity_cutoff=0.1 \
  baseline.diffusion_lambda=1.0 baseline.prior_predictions=$PRIOR \
  dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A \
  exp_name=ld_$EXP baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld/$EXP
```

Source: `outputs/homology_combiners/run_combiners.py` (combiners `deepgoplus`, `sprofgo_ours`, `sprofgo_ours_noprior`;
run with `PYTHONPATH` = branch `feat/sprofgo-combiner`). SPROF-GO's own search (very-sensitive, k=25, e-value 1e-3,
training and validation proteins as reference), used only for the authors'-code check, is the default of
`ensemble_combiner/sprofgo.yaml` (with a reference built from training and validation proteins) and of
`baseline/label_diffusion.yaml` (the baseline command above without the `k`, `sensitivity` and
`include_val_in_reference` overrides).

## 8. Seed ensembles and the CAFA 5 stacking

**Seed ensemble**: the mean score per (protein, term) over the five seed files, a missing pair counting as 0
(`outputs/pfresgo_esm1b/go_reps_5seed/run_all.py`, `pool_recipe_2x2/post_paper.py`):

```bash
python experiments/scripts/paper/seed_ensemble.py --out predictions/${EXP%_seed*}_mean/predictions_$A.csv \
  predictions/${EXP%_seed*}_seed{1,2,3,4,5}/predictions_$A.csv
```

**Seed ensemble + LD**: the `LabelDiffusionCombiner` diffuses the mean of its members, so the five seeds as members
(`ensemble_members/seed_ensemble.yaml`) give the 5-seed ensemble + LD in one run, with `$LD` and `$DATA` of Section 7.
Diffusion is linear in the prior, so this equals the paper's order (+LD per seed, then the mean of the five diffused
files) when all seeds are diffused with the same queries in one batch:

```bash
SEEDS=""; for i in 0 1 2 3 4; do
  SEEDS="$SEEDS ensemble_members.members.$i.filepath=predictions/${EXP%_seed*}_seed$((i+1))/predictions_$A.csv"; done
python -m profuse.ensemble ensemble_members=seed_ensemble $SEEDS $LD $DATA \
  exp_name=ld_e5_${EXP%_seed*} output_dir=combined/ld_e5/${EXP%_seed*}
```

**CAFA 5 comparison** (`profuse-oup/experiments/v7/cafa5_ensembles_v7.py`, from per-seed predictions of the CAFA 5
NK/LK targets), in this order:

1. `e5_<model>`: seed ensemble of the five seeds of one model (`seed_ensemble.py`).
2. `ld5_<model>`: +LD applied to each seed (Section 7), then the seed ensemble of the five diffused files. Diffusion
   is linear in the prior, so this equals diffusing the seed ensemble.
3. Cross-model ensembles `x_<models>`: the mean of the models' `e5` files, one weight per model (`seed_ensemble.py` over
   the `e5` files).
4. `<ensemble>_ws`: +WS with the ensemble file as the model member (Section 7).
5. `x_PMA_ld`: the mean of `ld5` over ProteinCNN (ESM), MeanPoolMLP and AttnPoolMLP; `x_PMA_wsld` and `e5_P_wsld`: the
   mean of the `_ws` file and the `ld` file.

The paper ran these steps with `EnsembleModel` + `WeightedSumCombiner(normalize_weights=True)` over file members (the
same mean; `seed_ensemble.py` reproduces a stored 5-seed ensemble exactly).

On the CAFA 5 targets (`profuse-oup/experiments/v7/cafa5_combos_v7.py`), +WS and +LD read a model's per-aspect
predictions of the targets and diffuse all targets of the aspect in one batch (BPO 2,239, CCO 1,882, MFO 1,179). +LD
reuses the reference that the Section 7 baseline-route command built in `baseline.work_dir` (the DIAMOND baseline's
`work_dir`, `$DMD`, gives the same scores); the DIAMOND member of +WS is the DIAMOND
baseline on the targets restricted to the min10 label space (entry `diamond_s10`):

```bash
ENTRY=proteincnn_esm_min10_seed$S              # a model seed (or seed ensemble)
TARGETS=cafa5_nklk/queries_$A.fasta            # NK and LK targets with ground truth in the aspect (build_inputs.py)
PRIOR_T=predictions/cafa5_nklk/$ENTRY/predictions_$A.csv   # its predictions of the targets (Section 9)
DIAMOND_T=predictions/cafa5_nklk/diamond_s10/predictions_${A}_diamond_s10.csv
python -m profuse.baseline mode=inference baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.identity_cutoff=0.1 baseline.diffusion_lambda=1.0 \
  baseline.prior_predictions=$PRIOR_T dataset.fasta_path=$TARGETS dataset.dataset_name=profuse-cafa5 \
  dataset.aspect=$A exp_name=ld_nklk baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld_nklk/$ENTRY
python -m profuse.ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DIAMOND_T ensemble_members.members.1.filepath=$PRIOR_T \
  dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu \
  inference.source=fasta inference.fasta_path=$TARGETS exp_name=ws_nklk output_dir=combined/ws_nklk/$ENTRY
```

## 9. Official CAFA 5 scoring (cafaeval)

The CAFA 5 No-knowledge (NK) and Limited-knowledge (LK) targets are scored with the CAFA-evaluator version the Zenodo
record 20186533 prescribes: the partial-knowledge fork https://github.com/claradepaolis/CAFA-evaluator-PK, commit
`e386b085e204ccfbd75a4f52c1a8b25987d8b465`, package `cafaeval` 1.2.1, in its own environment (the paper's was installed
with pip from a clone at that commit):

```bash
python -m venv cafaeval-pk
cafaeval-pk/bin/pip install "git+https://github.com/claradepaolis/CAFA-evaluator-PK@e386b085e204ccfbd75a4f52c1a8b25987d8b465"
```

Files: `full_evaluation/` of Zenodo 10.5281/zenodo.20186533 (`go-basic.obo` 2023-01-01, `IA_t0.tsv`, `known_t0.tsv`,
`toi_2025_03.tsv`, `eval_terms_{no_knowledge,limited}_2025_03.tsv`).

**Target inputs.** Source: `outputs/cafa5_nklk/build_inputs.py` (main checkout, untracked; run on 2026-11-04) and the
inline command, recorded only in the session log, that wrote the per-aspect query FASTAs right after it; ported as
`experiments/scripts/paper/build_cafa5_nklk_inputs.py` (paths as arguments, output layout below):

```bash
Z=cafa5_eval_zenodo/full_evaluation
NKLK=cafa5_nklk
python experiments/scripts/paper/build_cafa5_nklk_inputs.py $NKLK --zenodo $Z --profuse-cafa5 $B/profuse-cafa5 \
  --cafa5 $B/cafa5 --infer-dataset data/infer/profuse-cafa5-test --memmap $RES --mean-manifest $MEAN/manifest.json
```

- `$NKLK/dataset/`: the inference dataset of the 4,015 targets (NK 1,717, LK 2,298): `test_annotations.tsv` is the
  union of `eval_terms_no_knowledge_2025_03.tsv` and `eval_terms_limited_2025_03.tsv`; `train_*` are copied from the
  Section 2 inference dataset (the loader wants a training split; not used). Sequences: the profuse-cafa5 sequence for
  the 2,470 targets in profuse-cafa5, otherwise the CAFA 5 training or target FASTA (`*.fasta` under `$B/cafa5`).
- `$NKLK/queries_<ASPECT>.fasta`: the targets with ground truth in the aspect (BPO 2,239, CCO 1,882, MFO 1,179), the
  queries of the alignment baselines and of +WS and +LD (Section 8).
- **Target embeddings.** `$NKLK/store/residue-memmap` holds ESM-1b residues in the format of `$RES`: the rows of the
  2,469 targets in `$RES` are copied, the other 1,546 targets are embedded with live ESM-1b (`ESMProteinEncoder`, one
  sequence per batch, first 1,022 residues, GPU), after a check that live ESM-1b reproduces the stored rows of 14
  targets (12 random, the 2 longest; max relative difference 4.2e-7 in the paper's build). `$NKLK/store/residuemean`
  holds the mean of each target's rows in the format of `$MEAN`. Residue models read the first, MeanPoolMLP and
  LatentFusion the second. `--no-embeddings` writes only `dataset/` and the query FASTAs (enough for ProteinCNN
  (One-hot) and the alignment baselines). The build reads scattered rows of `$RES`: point `--memmap` at a copy on a
  local disk (the paper's build read the NVMe copy; on a network file system it takes far longer). With that, the
  build takes a few minutes, about 1.5 min of it live ESM-1b on one GPU; the stores take 9.4 GB.

**Predictions.** Source: `outputs/cafa5_nklk/predict_one.sh`, driven by `run_predict.py`, `run_predict_esm_mlp.sh` and
`run_predict_attnpool_mlprecipe.sh` (code: branch `scoring/cafa5-nklk`, `903706e`), and
`profuse-oup/experiments/v7/ca_mr_predict_nklk.sh` for CrossAttnFusion with the shared recipe (same procedure, main
checkout at `fd86240`, because the scoring branch predates the `CrossAttnFusion` class). Ported as
`experiments/scripts/paper/predict_cafa5_nklk.sh`; one aspect of one trained run:

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a run of Section 3
ENTRY=${EXP/_${a}_/_}                          # its entry: the run name without the aspect, proteincnn_esm_min10_seed$S
NKLK=$NKLK experiments/scripts/paper/predict_cafa5_nklk.sh residue models/profuse-cafa5-l-min10/$A/$EXP $A \
  predictions/cafa5_nklk/$ENTRY/predictions_$A.csv
```

The saved config of a run names its training feature stores, which lack the 1,546 targets outside profuse-cafa5. The
script therefore predicts from an inference copy of the run (`$NKLK/infer_runs/<ASPECT>_<run>`: checkpoint symlinked,
label maps copied) whose featuriser configs point at `$NKLK/store`, with `inference.enforce_label_space_match=false`
(each model predicts in its own label space; GO-query models need #241, which this branch has),
`inference.threshold=0.001`, batch 32. Arguments after the output path are passed to `profuse.inference`.

| Runs (Section 3) | FAMILY | Extra arguments |
|---|---|---|
| ProteinCNN (One-hot) | `sequence` | |
| ProteinCNN (ESM); CrossAttnFusion (both recipes) | `residue` | |
| AttnPoolMLP, shared recipe | `residue` | `inference.apply_hierarchy_constraint=false` |
| AttnPoolMLP, SPROF-GO recipe | `residue` | BCE: with and without `inference.apply_hierarchy_constraint=false`; MCLoss: none |
| MeanPoolMLP; LatentFusion | `protein` | |

The PFresGO-recipe CrossAttnFusion configs have no loader-side featuriser (trained before it was saved); the script
passes one for them, as `predict_one.sh` did. The paper's entries (`outputs/cafa5_nklk/entries.json`) are named
after the run-time run names without the aspect, e.g. `proteincnn_esm_min10_seed1`, `esm1b_mlp_seed0` (MeanPoolMLP,
the run without `seed=`), `attnpool_mlprecipe_seed1`, `go_protein_go_fusion_anc2vec_bce_seed1`,
`pfresgo_esm1b_sbert_seed1`; CrossAttnFusion with the shared recipe is `ca_mr_seed1`
(`profuse-oup/experiments/v7`). Seed ensembles (`e5_<model>`) are the mean of the five seed files (`seed_ensemble.py`,
Section 8).

**Alignment baselines on the targets** (`outputs/cafa5_nklk/align_baselines.sh`, step 2): the database built by the
Section 6 run of the aspect (its `baseline.work_dir`), queried with the targets of the aspect, then restricted to the
min10 label space (entries `<baseline>_s10`; `outputs/cafa5_nklk/make_cafa_inputs.py` wrote these restricted copies):

```bash
W=baselines/$BASE/$A                           # work_dir of the Section 6 run; $BASE and $SET as there
python -m profuse.baseline mode=inference baseline=$BASE $SET dataset.fasta_path=$NKLK/queries_$A.fasta \
  dataset.dataset_name=profuse-cafa5 dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W \
  output_dir=predictions/cafa5_nklk/${BASE}_base
LMAP10=models/profuse-cafa5-l-min10/$A/proteincnn_esm_min10_${a}_seed1/go_terms_to_ids.json   # any min10 run
python - $BASE $A $LMAP10 <<'EOF'
import json, os, sys, pandas as pd
base, a, lmap = sys.argv[1:]
df = pd.read_csv(f"predictions/cafa5_nklk/{base}_base/predictions_{a}_{base}.csv")
os.makedirs(f"predictions/cafa5_nklk/{base}_s10", exist_ok=True)
df[df.go_term_id.isin(set(json.load(open(lmap))))].to_csv(
    f"predictions/cafa5_nklk/{base}_s10/predictions_{a}_{base}_s10.csv", index=False)
EOF
```

The restricted copies are the +WS member of Section 8 (`DIAMOND_T`). The paper restricted with the label map of
`sprof_go_esm1b_rand_<a>_seed1`; every min10 run has the same label map (11,070 / 1,482 / 2,482 terms).

**Evaluator input.** One entry is one prediction set over the three aspects; `make_cafaeval_inputs.py` writes it in the
evaluator's format (tab-separated, no header, scores >= 0.001, alignment baselines restricted to the min10 label
space):

```bash
ENTRY=proteincnn_esm_min10_seed$S              # one entry: a model seed or an ensemble, all three aspects
P=predictions/cafa5_nklk/$ENTRY                # its predictions on the NK/LK targets, predictions_<ASPECT>.csv
mkdir -p cafa_inputs
python experiments/scripts/paper/make_cafaeval_inputs.py --out cafa_inputs/$ENTRY.tsv \
  --pred BPO=$P/predictions_BPO.csv --pred CCO=$P/predictions_CCO.csv --pred MFO=$P/predictions_MFO.csv
# alignment baseline: --pred <A>=predictions/cafa5_nklk/${BASE}_base/predictions_<A>_$BASE.csv for each aspect, plus
#   --label-map BPO=<min10 go_terms_to_ids.json> --label-map CCO=... --label-map MFO=...
```

**Scoring** (`outputs/cafa5_nklk/score_official.sh`), once per setting `no_knowledge` and `limited`:

```bash
Z=cafa5_eval_zenodo/full_evaluation
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_no_knowledge_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/no_knowledge
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_limited_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/limited
```

`cafaeval` is `cafaeval-pk/bin/cafaeval`. The Zenodo README uses `-threads 22`; the thread count does not change the
scores. The tables take F_max and S_min from `evaluation_all.tsv` and AUPR_w from `profuse evaluate` (the official
evaluator reports no AUPR).

## 10. What was validated on this branch

Validation ran in the profuse environment of the runs, with this branch first on `PYTHONPATH` and the variables of
Section 3 for each of BPO, CCO and MFO. No model was trained.

- **Composition.** Every `python -m profuse.{train,inference,baseline,ensemble,embed_protein}` command above composes
  with `--cfg job` appended (all G, BASE, SCHEME and SPLIT values, MCLoss and the MCM-off inference variant). Each
  composed `model`, `optimizer`, `objective`, `trainer`, `callbacks`, `dataset`, `seed`, `baseline` and `inference`
  section was compared with the `.hydra/config.yaml` of a reported seed-1 run of the same configuration and aspect.
  Apart from store paths (several runs read NVMe copies), ProteinCNN (One-hot and ESM), MeanPoolMLP (CAFA 5 and all
  five CAFA3 configurations), AttnPoolMLP (both recipes), CrossAttnFusion (shared recipe), ProteinCNN on CAFA3 min50
  and the BLASTp/DIAMOND baselines match exactly. The other differences are: `callbacks.early_stopping.patience` 3
  in ProteinCNN (ESM) BPO seed 1 (Section 3.1);
  `dataset.num_workers` 2 instead of 4 in the AttnPoolMLP shared-recipe MFO runs (data loading only); for the
  PFresGO-recipe CrossAttnFusion, the class name (`PFresGOFusion` at run time, `CrossAttnFusion` now) and the later
  option `residue_input_norm: false` (off by default, so the same model); StructGNN's `source_tag` (a name); the label
  maps that a saved LatentFusion config embeds and the dataset loader settings of Section 3.7; the MMseqs2 and
  Foldseek executable paths; and, for inference, the dataset path and the later key `apply_hierarchy_constraint`.
- **CLI options.** Every `profuse evaluate` command parses with `--help` appended (click rejects unknown options before
  printing help). For the argparse helpers and `cafaeval` (CAFA-evaluator-PK environment), every option used above
  appears in the tool's `--help`/`-h` output; the helper scripts' profuse imports and the APIs they call exist here.
- **Real runs.** `make_infer_dataset.py` rebuilds the paper's inference dataset byte for byte, and the manifest snippet
  of Section 5 rebuilds `cafa5_final_manifest.csv` byte for byte. `seed_ensemble.py` rebuilds the stored AttnPoolMLP
  (shared recipe) CCO 5-seed ensemble exactly. `make_cafaeval_inputs.py` rebuilds two stored cafaeval entries byte
  for byte (ProteinCNN (ESM) seed 1, and DIAMOND restricted to the min10 label space). For ProteinCNN (ESM) seed 1,
  CCO, from the stored predictions:
  - +WS (Section 7) with the stored min10 DIAMOND member reproduces the stored +WS predictions exactly (703,950 rows,
    max |diff| 0), with or without the fixed label space. With a fresh DIAMOND baseline run (Section 6) and the fixed
    label space, 2,017 scores differ (the DIAMOND caveat of Section 6); F_max,w .581 vs .583 on the full test set.
  - +LD with the `LabelDiffusionCombiner` (`ensemble_combiner=sprofgo`, one batch) gives the same 703,950 rows as the
    stored +LD file; 3,620 scores differ by more than 1e-6 (at most 1.4e-3), and `profuse evaluate` (Section 5) on it
    reproduces every value of the stored `metrics_best.csv` in All, `seq_30`, NK and LK. The reference built by the
    DIAMOND baseline and the one built by the label-diffusion baseline give identical +LD scores. The label-diffusion
    baseline route (Section 7) gives the same rows (2,436 scores differ, at most 1.1e-3) and also reproduces every
    stored metric.
  - Seed ensemble + LD with the combiner (`ensemble_members=seed_ensemble`, the five ProteinCNN (ESM) seeds) equals
    the mean of the five stored single-seed +LD files within 1.5e-3 (703,950 rows).
  - Zero-prior LD with the combiner gives the same 199,643 rows (426 proteins) as the stored file (max |diff| 1.5e-3)
    and reproduces the stored metrics (max |diff| 1e-4, in one AUPR_w value); the baseline route agrees likewise.
  - With the default batch of 16 queries instead of one batch, the combiner's +LD differs from the stored scores by up
    to 0.16 (NK F_max,w .590 vs .583), and zero-prior LD loses 158k of its 200k rows.
  - On the 1,882 CCO CAFA 5 targets (Section 8), +WS reproduces the stored predictions exactly (391,878 rows) and
    +LD gives the same 1,255,990 rows (max |diff| 6.2e-3; 340,491 vs 340,494 scores >= 0.001); these were not
    rescored with cafaeval.
- **CAFA 5 target inputs and predictions (Section 9).** Compared with the paper's files (`outputs/cafa5_nklk`,
  `predictions/cafa5_nklk` and the inputs that `build_inputs.py` wrote):
  - `build_cafa5_nklk_inputs.py` rebuilds `dataset/` (`test_sequences.fasta`, `test_annotations.tsv`, `train_*`) and
    the three query FASTAs byte for byte, and `embeddings_index.json` of the residue store byte for byte (4,015 targets,
    1,829,765 residues). The rows of the 2,469 targets copied from `$RES` are identical; the 1,546 live-embedded targets
    differ by at most 3.5e-5 (2.2e-6 relative; a new live ESM-1b run, the check against the stored rows gave 5.8e-7).
    In the residue-mean store, `index.json` is byte-identical, the 2,469 copied means are identical and the others
    within 5.7e-6; the manifest differs only in its build time.
  - `predict_cafa5_nklk.sh` composes (`--cfg job` appended) for one MFO run of each kind: ProteinCNN (One-hot and
    ESM), MeanPoolMLP, AttnPoolMLP (shared recipe, MCM off), CrossAttnFusion (shared and PFresGO recipe) and
    LatentFusion (anc2vec). The composed `inference` section equals that of the paper's prediction run apart from the
    dataset, run-copy and output paths, and the rewritten config of each inference copy equals the paper's copy apart
    from the store root.
  - Predictions on the targets with the rebuilt stores: ProteinCNN (ESM) seed 1 CCO gives the stored 365,961 rows
    plus 3 at the 0.001 threshold; MeanPoolMLP seed 1 MFO and LatentFusion (anc2vec) seed 1 MFO give the stored
    173,732 and 200,429 rows. In all three, the scores of targets copied from `$RES` are identical and those of
    live-embedded targets differ by at most 1.6e-5. With the paper's target stores, ProteinCNN (ESM) CCO and
    MeanPoolMLP MFO reproduce the stored prediction files byte for byte. They were not rescored with cafaeval.
  - DIAMOND on the CCO targets (`mode=inference`, from a copy of the paper's CCO work dir) reproduces the stored
    `diamond_base` file byte for byte (115,275 rows), and the min10 restriction snippet the stored `diamond_s10` file
    (112,221 rows). The BLASTp and MMseqs2 commands compose; their `baseline` and `dataset` sections equal the paper's
    apart from paths and the MMseqs2 executable.
- **PDBch scoring (Section 5).** Compared with `outputs/deepfri_pdbch_seeds/scoring` and `struct_novelty`:
  - `build_pdbch_scoring.py inputs` rebuilds `test_annotations.tsv`, `train_annotations.tsv`, `IA_pdbch_train.txt`
    and `test_annotations_seq_30.tsv` byte for byte. After `novelty`, `test_manifest.csv` equals the paper's in
    `uid`, `seq_30` and `struct_tm50` (the paper's file also has `struct_40`) and is byte-identical to
    `experiments/structgnn_pdbch/data/test_manifest.csv` (branch `experiments/deepfri-pdbch-structural-novelty`); the
    Foldseek hits are the paper's 152,556 hits in another row order; `test_novelty_k300.csv` and
    `test_annotations_struct_tm50.tsv` (667 chains) are byte-identical.
  - Re-scoring StructGNN (ESM) seed 1 CCO and Foldseek (TM-score) MFO with the two `profuse evaluate` commands of
    Section 5 on the rebuilt inputs reproduces the paper's `metrics_best.csv` and `metrics_full.csv` byte for byte in
    All, `seq_30` and `struct_tm50` (F_max,w .602 / .577 / .598 and .619 / .541 / .291).

## Not reproducible or not found

- **Alignment baseline files.** The reported BLASTp/DIAMOND/MMseqs2 predictions are stored team files; the commands
  that produced them were not recorded. Section 6 reproduces them closely, not exactly.
- **ESM-1b residue stores.** The invocations that built the residue shards, the memmap and the trimmed memmap (Section 2)
  were not recorded; the commands there are reconstructions with the repository's tools.
- **GO embedding stores.** The anc2vec and SBERT store invocations were not recorded.
- **Data releases (Section 2).** The GOA downloads and the snapshot rebuild (`create-dataset`) behind the final
  profuse-cafa5 releases were not rerun here (about 500 GB per snapshot; `current-swissprot` sequences change over
  time); the 13-code temporal split was rerun from the stored snapshots. The
  command that wrote `data/benchmarks/profuse-cafa5/test_trainvalref.csv` was not recorded. The CAFA5 min10 export
  reproduces the stored annotation rows but not their order (Python set order). The earlier `data/benchmarks/`
  datasets and CAFA3 releases (`data/releases/`) are inputs here, not rebuilt.
- **PDBch (Section 3.9).** The graph pre-build script (`outputs/deepfri_pdbch_seeds/prebuild_graphs.py`) is not in the
  repository; no StructGNN was retrained and Foldseek was not rerun here.
- **C3 → C5 seed 0.** The unseeded CAFA3 runs (seed 0) cannot be retrained to the same weights; the transfer row's
  seed-0 model is a second unseeded training, not the C3 → C3 seed-0 model.
- **FASTA inference.** `profuse.inference inference.source=fasta` fails on this code (`ProteinDataset.load_sequences`
  returns a dict); `experiments/scripts/paper/predict_fasta.py` is the script the paper used instead.
- **CAFA 5 NK/LK predictions.** The paper's scripts (`outputs/cafa5_nklk/build_inputs.py`, `predict_one.sh`, untracked
  in the main checkout) are ported to `experiments/scripts/paper/` (Section 9); the per-aspect query FASTAs were
  written by an inline command recorded only in the session log, which the port repeats. The predictions ran on branch
  `scoring/cafa5-nklk` (`903706e`; CrossAttnFusion with the shared recipe on `fd86240`), not on this branch; the
  inference fix they relied on (GO-query models predict in their own label space) is here as `fbcfba8` (#241). A new
  build of the target stores embeds the 1,546 targets outside profuse-cafa5 again with live ESM-1b, which is not
  bit-reproducible (differences up to 3.5e-5), so their predictions differ slightly (up to 1.6e-5 in the three runs
  checked; 3 extra rows at the 0.001 cut in ProteinCNN (ESM) CCO). Only those three runs and DIAMOND CCO were
  re-predicted here; the other prediction files were not, and no re-prediction was rescored with cafaeval.
- **PDBch scoring inputs.** The paper's builders (`outputs/deepfri_pdbch_seeds/prep_scoring.py`,
  `struct_novelty/run_k300.sh`, `make_novelty_subset.py`; the structure links were staged by an inline command in the
  session log) are ported as `build_pdbch_scoring.py` (Section 5). No file records how `test_annotations_seq_30.tsv`
  was written; the port's rule rebuilds it byte for byte. The paper's manifest also has `struct_40`, an older subset
  read from `data/benchmarks/pdbch_struct_subsets/test.csv` whose builder is not covered here; it is not a reported
  view.
- **Training on the final releases.** The models trained on the earlier min10 release; the final release changes its
  validation split (1,562 proteins), so early stopping on it could select other epochs.
- **Code drift.** The runs that predate `1c023ca` were not retrained on this branch; their reproduction here is
  expected but not checked.
