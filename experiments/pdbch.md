# PDBch: StructGNN and Foldseek

All PDBch runs of the paper: StructGNN (One-hot, ESM) for three aspects and five seeds, and the Foldseek baseline
with two transfer rules. The single-run commands are in [paper_reproduction.md](paper_reproduction.md).

```bash
profuse download-dataset --benchmark pdbch     # data/benchmarks/pdbch
```

## ESM-1b residue embeddings

Only StructGNN (ESM) needs them. Build them as in the paper guide's [Embeddings](paper_reproduction.md#embeddings)
section (ESM-1b residues, PDBch).

## StructGNN training

Run one job per aspect first, so that the graph cache is built before parallel runs.

```bash
mkdir -p logs/pdbch
for kind in onehot esm; do for A in MFO BPO CCO; do for S in 1 2 3 4 5; do
  SEED=$S ASPECTS=$A bash experiments/scripts/structgnn/run_structgnn_${kind}_pdbch.sh --skip-benchmark \
    > logs/pdbch/structgnn_${kind}_pdbch_s${S}_${A,,}.log 2>&1
done; done; done
```

Predictions: `predictions/pdbch/structgnn_<kind>/predictions_<A>_structgnn_<kind>_pdbch_s<seed>_<a>.csv`.

## Foldseek baseline

```bash
for scheme in bitscore_identity tm_score; do bash experiments/scripts/foldseek/run_foldseek_pdbch.sh $scheme; done
```

Predictions: `predictions/pdbch/foldseek_<scheme>/predictions_<A>_foldseek.csv`.

## Scoring

Views All, `seq_30` and `struct_tm50`, from the subset manifest in [data/pdbch_test_manifest.csv](data/pdbch_test_manifest.csv):

```bash
PDBCH=data/benchmarks/pdbch
GO19=data/raw/go/2019-11-01/go-basic.obo      # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
P=pdbch_scoring
python experiments/scripts/paper/build_pdbch_scoring.py inputs --pdbch $PDBCH --go-obo $GO19 --out $P   # ground truth and IA
profuse evaluate $P/test_annotations.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --test-subset-manifest experiments/data/pdbch_test_manifest.csv --test-subset seq_30 --test-subset struct_tm50 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/pdbch/$EXP/$A
```

To rebuild the `struct_tm50` subset:

```bash
profuse create-split structural_similarity --dataset $PDBCH --dataset-partition test \
  --dataset-similarity-partition train --structures-dir $PDBCH/pdb --thresholds 0.5 --foldseek-k 300 \
  --output data/benchmarks/pdbch_structural_novelty
```

## Foldseek on new structures

```bash
A=MFO; a=mfo
PDBCH=data/benchmarks/pdbch
SCHEME=bitscore_identity                       # bitscore_identity | tm_score
EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
FS="baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 baseline.foldseek_sensitivity=9.5 \
  baseline.structure_suffix=.pdb baseline.similarity_metric=pident"
```

Push the database to the Hugging Face Hub:

```bash
HF_ORG=your-org; HF_TOKEN=...
profuse baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  exp_name=$EXP $FS baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  baseline.push_to_hub=true baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${SCHEME}_$a baseline.hub_private=true \
  baseline.hub_token=$HF_TOKEN output_dir=predictions/pdbch/foldseek_$SCHEME
```

Predict a directory of query structures (`<query_uid>.pdb`) with the local database:

```bash
QUERY_DIR=/absolute/path/to/query_structures
profuse baseline mode=inference baseline=foldseek dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  dataset.dataset_name=pdbch exp_name=${EXP}_inference $FS baseline.work_dir=$RUN \
  baseline.query_input_dir=$QUERY_DIR output_dir=predictions/pdbch/${EXP}_inference
```

or with the database from the Hub:

```bash
profuse baseline mode=inference baseline=foldseek baseline.load_from_hub=true \
  baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${SCHEME}_$a baseline.hub_token=$HF_TOKEN \
  dataset=pdb dataset.source=$PDBCH dataset.aspect=$A dataset.dataset_name=pdbch $FS \
  baseline.query_input_dir=$QUERY_DIR output_dir=predictions/pdbch/${EXP}_inference
```
