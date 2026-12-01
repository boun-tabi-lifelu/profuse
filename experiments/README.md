# Experiments

Commands for running protein function prediction experiments with profuse, from the repository root.

| Step | Command |
|---|---|
| Download a benchmark | `profuse download-dataset --benchmark <name>` |
| Build a dataset | `profuse create-dataset --name <name> --evidence-codes <codes> ...` |
| Split it | `profuse create-split <random \| temporal \| species \| sequence_similarity \| structural_similarity> --dataset <name>` |
| Embed proteins | `profuse embed encoder=<esm1b \| esm \| ...> pooling=<mean \| none> ...` |
| Train a model | `profuse train model=<config> ...` ([configs/model/](configs/model/)) |
| Predict | `profuse inference ...` |
| Run a search baseline | `profuse baseline baseline=<blast \| diamond \| mmseqs2 \| foldseek \| label_diffusion> ...` |
| Combine predictions | `profuse ensemble ensemble_combiner=<deepgoplus \| sprofgo \| weighted_sum \| meta_rf \| primary_fallback> ...` |
| Evaluate | `profuse evaluate <ground truth> <predictions> ...` |
| Plot precision-recall curves | `profuse plot-pr-curves ...` |

## Guides

- [paper_reproduction.md](paper_reproduction.md): every command behind the paper's results.
- [pdbch.md](pdbch.md): StructGNN and Foldseek on PDBch.
- [cafa3_split_sensitivity.md](cafa3_split_sensitivity.md): MeanPoolMLP on the CAFA3 train/validation repartitions.
- [configs/README.md](configs/README.md): the experiment configs.
- [scripts/README.md](scripts/README.md): the runner scripts.

## One experiment, start to finish

MeanPoolMLP on profuse-cafa5, MFO, one seed. Download the data and create the train/validation view as in the paper
guide's [Data](paper_reproduction.md#data) section.

```bash
A=MFO; a=mfo; S=1                              # aspect (BPO | CCO | MFO), its lower case, seed
REL=data/releases; TV=data/train_views
```

**Embed** (GPU):

```bash
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean
profuse embed dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null \
  dataset.download_if_missing=false encoder=esm1b pooling=mean embedding.output_dir=$MEAN
```

**Train:**

```bash
OBO=$REL/profuse-cafa5/go-basic.obo
EXP=meanpoolmlp_min10_${a}_seed$S
RUN=models/profuse-cafa5-l-min10/$A/$EXP
profuse train model=esm_precomputed_preset \
  dataset=profuse-cafa5 dataset.source=$TV/profuse-cafa5-L-min10 dataset.format=null dataset.dataset_name=null \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A model.aspect=$A test=false \
  model.featuriser.precomputed_cfg.manifest_path=$MEAN/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN model.featuriser.precomputed_cfg.local_dir=$MEAN \
  'model.head.hidden_dims=[512,512]' model.head.dropout=0.1 \
  dataset.batch_size=128 dataset.num_workers=4 trainer.max_epochs=50 \
  seed=$S exp_name=$EXP hydra.run.dir=$RUN
```

**Predict:**

```bash
profuse inference inference.model_source=local inference.model_dir=$RUN/checkpoints \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=$PWD/predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$REL/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

**Evaluate** (views All and low-homology `seq_30`; scores in `results/$EXP/$A/<view>/metrics_best.csv`):

```bash
profuse evaluate $REL/profuse-cafa5/test_annotations.tsv predictions/$EXP/predictions_$A.csv \
  --go-obo $OBO --ia-file $REL/profuse-cafa5/IA.txt \
  --test-subset-manifest $REL/profuse-cafa5/test.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

## Conventions

- `profuse train`, `inference`, `baseline`, `ensemble` and `embed` take Hydra overrides (`key=value`); add `--cfg job`
  to print the config without running. `profuse evaluate` takes options.
- Set `WANDB_MODE=disabled` to run without a W&B account.
- Outputs: `models/<dataset>/<ASPECT>/<run>/`, `predictions/<run>/predictions_<ASPECT>.csv`
  (`protein_id,go_term_id,score`), `results/<run>/<ASPECT>/<view>/metrics_best.csv`.
