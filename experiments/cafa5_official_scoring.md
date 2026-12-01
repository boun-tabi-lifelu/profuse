# Official CAFA 5 scoring

Scoring profuse-cafa5 models on the official CAFA 5 no-knowledge (NK) and limited-knowledge (LK) targets. Needs
trained models and alignment baseline runs from [paper_reproduction.md](paper_reproduction.md).

```bash
A=BPO; a=bpo                                   # aspect: BPO | CCO | MFO, and in lower case
S=1                                            # seed
REL=data/releases                              # the unpacked release archives
OBO=$REL/profuse-cafa5/go-basic.obo
RES=data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap   # ESM-1b residue memmap
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean                  # ESM-1b protein means
profuse download-dataset --benchmark cafa5                                # CAFA 5 Kaggle data
```

## 1. Install the evaluator

```bash
python -m venv cafaeval-pk
cafaeval-pk/bin/pip install "git+https://github.com/claradepaolis/CAFA-evaluator-PK@e386b085e204ccfbd75a4f52c1a8b25987d8b465"
```

## 2. Download the evaluation files

`full_evaluation/` of Zenodo [10.5281/zenodo.20186533](https://doi.org/10.5281/zenodo.20186533) into
`cafa5_eval_zenodo/full_evaluation`.

## 3. Build the target inputs

Writes the target dataset, per-aspect query FASTAs (`$NKLK/queries_<ASPECT>.fasta`) and ESM-1b stores for the
targets (`$NKLK/store`). `--no-embeddings` skips the stores.

```bash
Z=cafa5_eval_zenodo/full_evaluation
NKLK=cafa5_nklk
python experiments/scripts/paper/build_cafa5_nklk_inputs.py $NKLK --zenodo $Z --profuse-cafa5 $REL/profuse-cafa5 \
  --cafa5 data/benchmarks/cafa5 --memmap $RES --mean-manifest $MEAN/manifest.json
```

## 4. Predict the targets

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a training run
ENTRY=${EXP/_${a}_/_}                          # its entry: the run name without the aspect
NKLK=$NKLK OBO=$OBO experiments/scripts/paper/predict_cafa5_nklk.sh residue models/profuse-cafa5-l-min10/$A/$EXP $A \
  predictions/cafa5_nklk/$ENTRY/predictions_$A.csv
```

| Runs | First argument | Extra arguments |
|---|---|---|
| ProteinCNN (One-hot) | `sequence` | |
| ProteinCNN (ESM); CrossAttnFusion | `residue` | |
| AttnPoolMLP | `residue` | `inference.apply_hierarchy_constraint=false` |
| MeanPoolMLP; LatentFusion | `protein` | |

## 5. Alignment baselines on the targets

Restricted to the min10 label space (entries `<baseline>_s10`):

```bash
BASE=diamond                                   # diamond | blast | mmseqs2
case $BASE in
  diamond) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;
  blast)   SET="baseline.k=300 baseline.e_value=0.001" ;;
  mmseqs2) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;   # -s 5.7
esac
W=baselines/$BASE/$A                           # work_dir of the alignment baseline run on profuse-cafa5
LMAP10=models/profuse-cafa5-l-min10/$A/proteincnn_esm_min10_${a}_seed1/go_terms_to_ids.json   # any min10 run
profuse baseline mode=inference baseline=$BASE $SET dataset.fasta_path=$NKLK/queries_$A.fasta \
  dataset.dataset_name=profuse-cafa5 dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W \
  output_dir=predictions/cafa5_nklk/${BASE}_base
python - predictions/cafa5_nklk/${BASE}_base/predictions_${A}_$BASE.csv $LMAP10 \
    predictions/cafa5_nklk/${BASE}_s10/predictions_${A}_${BASE}_s10.csv <<'EOF'
import json, os, sys, pandas as pd
src, lmap, out = sys.argv[1:]
df = pd.read_csv(src)
os.makedirs(os.path.dirname(out), exist_ok=True)
df[df.go_term_id.isin(set(json.load(open(lmap))))].to_csv(out, index=False)
EOF
```

## 6. Combine with homology

+LD and +WS on the targets, per seed or for a seed ensemble (`experiments/scripts/paper/seed_ensemble.py` over the
seeds' target predictions). For LD without a model prior, pass an empty prior file and
`baseline.prior_label_map=<a model's go_terms_to_ids.json>`.

```bash
ENTRY=proteincnn_esm_min10_seed$S              # a model seed (or seed ensemble)
TARGETS=cafa5_nklk/queries_$A.fasta            # NK and LK targets with ground truth in the aspect
PRIOR_T=predictions/cafa5_nklk/$ENTRY/predictions_$A.csv   # its predictions of the targets
DIAMOND_T=predictions/cafa5_nklk/diamond_s10/predictions_${A}_diamond_s10.csv
profuse baseline mode=inference baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.identity_cutoff=0.1 baseline.diffusion_lambda=1.0 \
  baseline.prior_predictions=$PRIOR_T dataset.fasta_path=$TARGETS dataset.dataset_name=profuse-cafa5 \
  dataset.aspect=$A exp_name=ld_nklk baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld_nklk/$ENTRY
profuse ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DIAMOND_T ensemble_members.members.1.filepath=$PRIOR_T \
  dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu \
  inference.source=fasta inference.fasta_path=$TARGETS exp_name=ws_nklk output_dir=combined/ws_nklk/$ENTRY
```

`combined/ld_reference/$A` is the reference of a label-diffusion baseline run on profuse-cafa5; the DIAMOND baseline's
`work_dir` (`baselines/diamond/$A`) works too.

## 7. Write the evaluator input

```bash
ENTRY=proteincnn_esm_min10_seed$S              # one entry: a model seed or an ensemble, all three aspects
P=predictions/cafa5_nklk/$ENTRY                # its predictions on the NK/LK targets, predictions_<ASPECT>.csv
mkdir -p cafa_inputs
python experiments/scripts/paper/make_cafaeval_inputs.py --out cafa_inputs/$ENTRY.tsv \
  --pred BPO=$P/predictions_BPO.csv --pred CCO=$P/predictions_CCO.csv --pred MFO=$P/predictions_MFO.csv
# alignment baseline from the unrestricted file: add --label-map BPO=<go_terms_to_ids.json> --label-map CCO=... --label-map MFO=...
```

## 8. Score

F_max,w is the maximum of `f_w` in `evaluation_all.tsv`, S_min,w the minimum of `s_w`; the CAFA 5 ranking uses the
maximum of `f_micro`.

```bash
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_no_knowledge_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/no_knowledge
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_limited_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/limited
```

`cafaeval` is `cafaeval-pk/bin/cafaeval`.

**AUPR_w**, from the same ground truth in `cafa5-official-nklk`:

```bash
R=$REL/cafa5-official-nklk
profuse evaluate $R/test_annotations.tsv predictions/cafa5_nklk/$ENTRY/predictions_$A.csv \
  --go-obo $R/go-basic.obo --ia-file $R/IA.txt --propagate-mode fill --th-step 0.001 \
  --allow-orphans False --exclude-generic True --exclude-terms "$(paste -sd, $R/non_toi_terms.txt)" \
  --test-subset-manifest $R/test.csv --test-subset NK --test-subset LK --save-dir results/cafa5_nklk/$ENTRY/$A
```
