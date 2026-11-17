# Experiments

How the paper's experiments are run, and how to run your own the same way.

```
experiments/
├── README.md                  this page: one experiment end to end, how to adapt it, guide index
├── paper_reproduction.md      every command behind the paper's results
├── attnpoolmlp.md             model notes: AttnPoolMLP (SPROF-GO's attention pooling)
├── crossattnfusion.md         model notes: CrossAttnFusion (PFresGO's GO decoder)
├── pdbch.md                   StructGNN and Foldseek on PDBch
├── cafa3_split_sensitivity.md CAFA3 train/validation repartitions
├── cafa6_evaluation.md        CAFA6 final evaluation (May 2026 ground truth)
├── data/                      small data files of the guides (PDBch test-subset manifest)
├── configs/                   Hydra configs: models, datasets, heads, ensembles (configs/README.md)
└── scripts/                   runners and helpers (scripts/README.md)
```

## One experiment, end to end

Every experiment is the same five steps: **data → embeddings → train → predict → evaluate**, one GO aspect and one
seed at a time. The example trains MeanPoolMLP (an MLP on mean-pooled ESM-1b embeddings, the cheapest model of the
paper) on profuse-cafa5 for MFO.

**0. Setup.** Install profuse in a Python 3.10 environment (`pip install -e ".[hf,training]"`) and run everything from the
repository root.

```bash
export WANDB_MODE=disabled
A=MFO; a=mfo; S=1                              # aspect (BPO | CCO | MFO), its lower case, seed
REL=data/releases; TV=data/train_views
```

**1. Data.** Download the released archives from the Hugging Face dataset repository
[lifelu/profuse-datasets](https://huggingface.co/datasets/lifelu/profuse-datasets) and unpack them into
`$REL`; the example uses `profuse-cafa5` and `profuse-cafa5-L-min10`. The test set of a release is not restricted to
the training label space, so models train from a view without the test files; the label space then comes from the
training data alone.

```bash
huggingface-cli download lifelu/profuse-datasets --repo-type dataset --local-dir $REL --exclude "other_benchmarks/*"
(cd $REL && sha256sum -c SHA256SUMS && for z in *.zip; do unzip -q -o $z; done)
r=profuse-cafa5-L-min10
mkdir -p $TV/$r && ln -sf $(realpath $REL/$r)/{train,val}* $(realpath $REL/$r)/*.obo $TV/$r/
```

**2. Embeddings.** MeanPoolMLP reads one ESM-1b vector per protein. Build the store once (GPU):

```bash
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean
profuse embed dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null \
  dataset.download_if_missing=false encoder=esm1b pooling=mean embedding.output_dir=$MEAN
```

**3. Train.** `model=` picks a config from [configs/model/](configs/model/); everything after it is an override.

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

The run directory holds the best checkpoint (`checkpoints/best_model.ckpt`, lowest validation loss), the config that
rebuilds the model (`checkpoints/config.yaml`) and the label map (`go_terms_to_ids.json`).

**4. Predict** the test split of the release. The model predicts in its own label space.

```bash
profuse inference inference.model_source=local inference.model_dir=$RUN/checkpoints \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=$PWD/predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$REL/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

**5. Evaluate** against the release's test annotations, with its ontology and IA weights. `--test-subset` adds a
view for a column of a subset manifest; here the low-homology proteins (`seq_30`) of the release's `test.csv`.

```bash
profuse evaluate $REL/profuse-cafa5/test_annotations.tsv predictions/$EXP/predictions_$A.csv \
  --go-obo $OBO --ia-file $REL/profuse-cafa5/IA.txt \
  --test-subset-manifest $REL/profuse-cafa5/test.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

`results/$EXP/$A/All/metrics_best.csv` and `.../subset_seq_30/metrics_best.csv` hold the scores: the two
profuse-cafa5 views of the paper. Its NK and LK results are on the official CAFA 5 targets
([paper guide](paper_reproduction.md#official-cafa-5-scoring-cafaeval)).

**6. Repeat over seeds and aspects, report mean ± SD.** Run steps 3-5 for seeds 1-5 and each aspect, then collect
the per-seed scores. Report the mean and standard deviation of the per-seed scores, not the score of averaged
predictions (that is a seed ensemble, a different model:
[paper guide](paper_reproduction.md#seed-ensembles-and-the-cafa-5-stacking)).

```bash
python - results 'meanpoolmlp_min10_mfo_seed*' MFO <<'EOF'
import glob, sys, pandas as pd
root, runs, aspect = sys.argv[1:]
rows = []
for d in sorted(glob.glob(f"{root}/{runs}/{aspect}")):
    for view in sorted(glob.glob(f"{d}/*/metrics_best.csv")):
        m = pd.read_csv(view).set_index("best_metric")
        rows.append({"view": view.split("/")[-2], "F_max": m.loc["f", "f"], "F_max,w": m.loc["f_w", "f_w"],
                     "S_min,w": m.loc["s_w", "s_w"], "AUPR_w": m.loc["f_w", "aupr_w"],
                     "AUPR_t": m.loc["f_w", "aupr_term_macro"]})
print(pd.DataFrame(rows).groupby("view").agg(["mean", "std", "count"]).round(3).T)
EOF
```

## Running your own experiment

Start from the example above, or from the paper's command for the closest model
([paper_reproduction.md](paper_reproduction.md#training)), and change one thing at a time.

| To change | Do this |
|---|---|
| The model | Pick another `model=<name>` from [configs/model/](configs/model/) (the paper's models are listed in [configs/README.md](configs/README.md)), or add `configs/model/<my_model>.yaml`; Hydra finds it by name. A new architecture: `docs/source/tutorials/new_model.md`. |
| Head, optimiser, budget | Override on the command line: `model.head.hidden_dims=[1024,512]`, `optimizer.optimizer.lr=2e-4`, `objective=mcloss`, `trainer.max_epochs=20`, `callbacks.early_stopping.patience=4`. The defaults are in `profuse/conf/train.yaml`. |
| The input features | Residue-level models read a residue store in the dataloader (`+dataset.featurize_in_dataloader=true`, `model.featuriser.cfg.precomputed_cfg.cache_dir=<store>`); protein-level models read a protein store as in the example. Building stores: [paper guide](paper_reproduction.md#embeddings). |
| The label space | Train on another release (`profuse-cafa5-L-min50`, a `_tv` repartition, a CAFA3 release); the test set and the scoring stay the same within a benchmark family. |
| The dataset | Any directory in the release layout works as `dataset.source`. Build one with `profuse create-dataset` and `profuse create-split` (`docs/source/tutorials/dataset_creation.md`, `split_creation.md`) or the steps in [scripts/README.md](scripts/README.md#dataset-generation). |
| Add homology | Run an alignment baseline, then combine prediction files: +WS and +LD ([paper guide](paper_reproduction.md#homology-combinations-ws-ld)). |
| Many aspects and seeds | Loop the commands, or use a split runner of [scripts/](scripts/README.md) (`run/train_and_benchmark_splits.sh` trains each aspect in turn). |

Before you trust a number:

- **Print the config.** Append `--cfg job` to a `profuse train|inference|baseline|ensemble|embed` command to see the composed config
  without running it. The config of a finished run is `checkpoints/config.yaml`.
- **Same test set, ontology and IA** for every model you compare: the release's `test_annotations.tsv`,
  `go-basic.obo` and `IA.txt`. The weighted metrics change with the IA file.
- **Label space from the training data.** Train from a train/validation view (step 1), or the label space also
  contains terms that occur only in the test set.
- **Per-seed scores.** Five seeds, mean ± SD (step 6).
- **Homology changes the question.** Report a model with and without +WS / +LD as separate rows, and compare
  against the alignment baseline alone.

## Guides

- [paper_reproduction.md](paper_reproduction.md), the paper guide: released datasets and embeddings, the training
  recipe of every model, inference, evaluation on profuse-cafa5, CAFA3 and PDBch, alignment baselines, homology
  combinations +WS and +LD, seed ensembles and the CAFA 5 stacking, official CAFA 5 scoring.
- [attnpoolmlp.md](attnpoolmlp.md): AttnPoolMLP, SPROF-GO's attention pooling on ESM-1b residues, and SPROF-GO's
  full model: how it maps to SPROF-GO, the hierarchy max constraint (MCM, MCLoss), differences from SPROF-GO, training cost.
- [crossattnfusion.md](crossattnfusion.md): CrossAttnFusion, PFresGO's GO-term decoder on ESM-1b residues: how the
  decoder fuses protein and GO terms, its components, differences from PFresGO, compute.
- [pdbch.md](pdbch.md): StructGNN and Foldseek on PDBch: residue embeddings, the 30 StructGNN runs, the Foldseek
  baseline (also on new structures and from the Hugging Face Hub), scoring with the low-homology and
  structural-novelty subsets.
- [cafa3_split_sensitivity.md](cafa3_split_sensitivity.md): MeanPoolMLP on the CAFA3 random and 30%-identity
  train/validation repartitions, with a runner that trains, predicts and scores them.
- [cafa6_evaluation.md](cafa6_evaluation.md): the CAFA6 final evaluation: the `cafa6` benchmark with the May 2026
  ground truth, the Kaggle metric and leaderboard, and how to score against it.
- [scripts/README.md](scripts/README.md): the runners (one folder per model or tool), the helpers of the paper
  guide (`paper/`), embedding and dataset-generation scripts.
- [configs/README.md](configs/README.md): the experiment Hydra configs, how Hydra finds them, the configs of the
  paper's models, the prediction-head presets.

## Conventions

- Commands run from the repository root. `profuse train`, `profuse inference`, `profuse baseline`, `profuse ensemble`
  and `profuse embed` run the Hydra entry points `profuse.train`, `profuse.inference`, `profuse.baseline`,
  `profuse.ensemble` and `profuse.embed_protein` (as `python -m <module>`) and take Hydra overrides; `profuse
  evaluate` and the other commands take options.
- Select GPUs with `CUDA_VISIBLE_DEVICES`. Set `WANDB_MODE=disabled` (or `offline`) to run without a W&B account.
- Aspects are `BPO`, `CCO` and `MFO`; run names carry the aspect in lower case and the seed
  (`<model>_<aspect>_seed<N>`).
- Outputs: `models/<dataset>/<ASPECT>/<run>/`, `predictions/<run>/predictions_<ASPECT>.csv`
  (`protein_id,go_term_id,score`), `results/<run>/<ASPECT>/<view>/metrics_best.csv`.
- The guides share the shell variables of the paper guide's [Training](paper_reproduction.md#training) section (`A`, `a`, `S`, `REL`, `TV`, `OBO`, `RES`,
  `MEAN`).
