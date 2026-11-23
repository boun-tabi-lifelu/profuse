# Training Ensemble Models

An ensemble in profuse combines, for each protein, the GO term scores of several predictors (members): trained
neural models, alignment baselines, or stored prediction files. A combiner merges the member scores in a shared label
space. `profuse/ensemble.py` runs an ensemble from Hydra configs. [Homology Combinations and Seed
Ensembles](homology_combinations.md) uses the same module from Python for the weighted-sum (+WS), label-diffusion
(+LD) and seed-ensemble recipes.

## Components

### Members

Each member has a `name` and a `weight` (default 1.0) and returns `(protein_id, go_term_id, score)` triples.

| Class | Input | Behaviour |
|---|---|---|
| `NeuralEnsembleMember` | `model` (e.g. `BaseModel.load_from_dir`), `id2label`, `use_probabilities` | Runs inference; applies a sigmoid to the logits when `use_probabilities: true`. `id2label` is a GO→index or index→GO map, or a path to one in JSON; if null, the model's own `id2label` is used. |
| `BaselineEnsembleMember` | `baseline` (e.g. `DiamondBaseline`) | Runs the alignment search at inference time. The baseline's `work_dir` must hold its database and `train_records.pkl`. |
| `FilePredictionEnsembleMember` | `filepath`, optional `delimiter` | Reads stored predictions with the columns `protein_id`, `go_term_id`, `score`; the delimiter is a comma for `.csv` and a tab otherwise. |

Member configs (`ensemble_members=<name>`) are in `profuse/conf/ensemble_members/` (`file_neural`, the default;
`file_dual`; `diamond_cnn`, for the `deepgoplus` combiner) and `experiments/configs/ensemble_members/`.

### Label space

- `BatchLocalLabelSpace` (the default, used when `ensemble.label_space` is null): the label space of a batch is the
  union of the GO terms its members predict for it. Members with different label spaces are combined over that union.
- `GlobalFixedLabelSpace(label_map, unknown_label_policy="warn", dtype=float32)`: a fixed GO→index map. Terms outside
  it are dropped (`unknown_label_policy`: `drop`, `warn` or `error`). `MetaLearnerCombiner` and
  `LabelDiffusionCombiner` require it; for `MetaLearnerCombiner` without a configured label space,
  `profuse/ensemble.py` uses the dataset's label map.

In both, a term a member did not score for a protein has score 0.

### Combiners

Combiner configs are in `profuse/conf/ensemble_combiner/`:

| Config | Combiner | Score |
|---|---|---|
| `weighted_sum` (default) | `WeightedSumCombiner`, `normalize_weights: true` | weighted mean `Σ_m w_m s_m / Σ_m w_m`, per protein and term |
| `deepgoplus` | `WeightedSumCombiner`, `normalize_weights: false`, `AlphaWeightResolver` | `alpha * diamond + (1 - alpha) * cnn`, alpha per GO aspect (DIAMOND: MFO 0.55, BPO 0.59, CCO 0.46); members must be named `diamond` and `cnn` |
| `primary_fallback` | `WeightedSumCombiner`, `PrimaryFallbackWeightResolver` | the `diamond` member alone for proteins where it has a score above `presence_eps` (0.01); the weighted mean of all members elsewhere |
| `sprofgo` | `LabelDiffusionCombiner` | label diffusion of the member scores over a homology graph ([Homology Combinations](homology_combinations.md)) |
| `meta_rf`, `meta_rf_load` | `MetaLearnerCombiner` | a scikit-learn `RandomForestClassifier` (`n_estimators: 300`) on the concatenated member scores; `meta_rf` fits it, `meta_rf_load` loads a saved one (`meta_estimator_path`) |

With `normalize_weights: false`, `WeightedSumCombiner` returns the weighted sum without dividing by the sum of the
weights. A missing member score counts as 0 and its weight still enters the denominator of the mean.

```yaml
# profuse/conf/ensemble_combiner/weighted_sum.yaml
combiner:
  _target_: profuse.models.ensemble.base.WeightedSumCombiner
  normalize_weights: true

# profuse/conf/ensemble_combiner/meta_rf.yaml
combiner:
  _target_: profuse.models.ensemble.base.MetaLearnerCombiner
  meta_estimator:
    _target_: sklearn.ensemble.RandomForestClassifier
    n_estimators: 300
    n_jobs: -1
```

### Modes, inputs and outputs

- `mode`: `inference` (default); `meta_train` fits the meta-learner on `meta_split` (default `val`) and saves it to
  `<run dir>/meta_learner/meta_estimator.pkl`; `meta_test` loads it from `meta_estimator_path` and predicts the test
  split; `meta_full` does both in one run.
- `inference.source`: `dataset` (the test split of `dataset`) or `fasta` (`inference.fasta_path`, batched by
  `inference.batch_size`).
- Output: `<output_dir>/predictions_<aspect>_<exp_name>.csv` with the columns `protein_id,go_term_id,score`. Without
  `output_dir`, predictions go to `<run dir>/predictions`, where the run dir is
  `models/<dataset_name>/<aspect>/<exp_name>/`. An existing file is not overwritten; a suffix `_1`, `_2`, ... is added.

## Pipeline

1. Compose the `ensemble_members`, `ensemble_combiner` and `dataset` configs (`profuse/conf/ensemble.yaml`).
2. Instantiate the members: a neural member loads its checkpoint, a file member loads its predictions.
3. For each batch of proteins, collect the triples of every member: the neural member runs the model, the file member
   looks up the stored scores.
4. Map the triples to a `[num_members, batch_size, num_labels]` tensor in the label space and combine them into
   `[batch_size, num_labels]`.
5. Save the combined scores.

## Example 1: DeepGOPlus + DIAMOND

```bash
export PROFUSE_DATA_DIR=~/profuse/profuse_data/

profuse ensemble \
    ensemble_members=cafa3_deepgoplus_diamond_mfo \
    dataset=cafa3 \
    dataset.aspect=MFO \
    exp_name=ensemble_diamond \
    output_dir=predictions/cafa3/ensemble_diamond

profuse benchmark run cafa3 \
    predictions/cafa3/ensemble_diamond/predictions_MFO_ensemble_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/ensemble_diamond/mfo/
```

- `dataset=cafa3 dataset.aspect=MFO`: the dataset to predict; it must match the dataset the members were trained on.
- `ensemble_members=cafa3_deepgoplus_diamond_mfo`: the member config
  `experiments/configs/ensemble_members/cafa3_deepgoplus_diamond_mfo.yaml`. The combiner is the default
  `weighted_sum`.
- `exp_name`, `output_dir`: the combined predictions are written to `<output_dir>/predictions_<aspect>_<exp_name>.csv`
  (`..._1.csv`, `..._2.csv`, ... if the file exists).

The member config combines a DeepGOPlus checkpoint with stored DIAMOND predictions (from
[Training Alignment-Based Baselines](baseline_training.md)):

```yaml
# experiments/configs/ensemble_members/cafa3_deepgoplus_diamond_mfo.yaml
members:
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: deepgoplus
    weight: 0.45
    use_probabilities: true
    id2label: ${dataset.label_map_path}
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_mfo/checkpoints
      filename: best_model.ckpt

  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: diamond
    filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
    weight: 0.55
```

The weights are DeepGOPlus' per-aspect alpha: the alignment member gets alpha (MFO 0.55, BPO 0.59, CCO 0.46) and the
neural member `1 - alpha`. They sum to 1, so the weighted mean of `weighted_sum` equals the weighted sum.
`experiments/configs/ensemble_members/` holds the same configs for the other aspects and for MMseqs2:
`cafa3_deepgoplus_{diamond,mmseqs2}_{mfo,bpo,cco}` and `cafa3_deepgoplus_{diamond,mmseqs2}_s50_{mfo,bpo,cco}`.

## Example 2: DeepGOPlus (s50) + DIAMOND

A neural model trained with `support_threshold=50` predicts only GO terms with at least 50 training examples
(633 terms for CAFA3 MFO, against 6393 in the full label map). Pass the same threshold to the dataset:

```bash
profuse ensemble \
    ensemble_members=cafa3_deepgoplus_diamond_s50_mfo \
    dataset=cafa3 \
    +dataset.support_threshold=50 \
    dataset.aspect=MFO \
    exp_name=ensemble_diamond_s50 \
    output_dir=predictions/cafa3/ensemble_diamond_s50

profuse benchmark run cafa3 \
    predictions/cafa3/ensemble_diamond_s50/predictions_MFO_ensemble_diamond_s50.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/ensemble_diamond_s50/mfo/
```

```yaml
# experiments/configs/ensemble_members/cafa3_deepgoplus_diamond_s50_mfo.yaml
members:
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: deepgoplus_s50
    weight: 0.45  # 1 - 0.55
    use_probabilities: true
    id2label: ${dataset.label_map_path}
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50_mfo/checkpoints
      filename: best_model.ckpt
      config_override:
        _convert_: all

  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: diamond
    filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
    weight: 0.55
```

The DIAMOND predictions cover all GO terms, the neural member only the filtered ones. With the default
`BatchLocalLabelSpace`, the ensemble scores the union of both, and a term only one member predicts gets 0 from the
other:

```text
GO:0003677  neural 0.92, DIAMOND 0.88  ->  0.45 * 0.92 + 0.55 * 0.88 = 0.898
GO:0003824  neural 0.85, DIAMOND 0.79  ->  0.45 * 0.85 + 0.55 * 0.79 = 0.817
GO:0000001  DIAMOND only, 0.12         ->  0.45 * 0.00 + 0.55 * 0.12 = 0.066
```

## Ensembles with more members

Any number of members can be combined; with `weighted_sum` their weights are normalised:

```yaml
members:
  # Neural member 1: DeepGOPlus
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: deepgoplus_s50
    weight: 0.40
    id2label: null            # required key; null uses the model's own label map
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/deepgoplus_s50/checkpoints
      filename: best_model.ckpt

  # Neural member 2: ESM-based model
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: esm_classifier_s50
    weight: 0.35
    id2label: null
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/esm_classifier_s50/checkpoints
      filename: best_model.ckpt

  # Alignment member 1: DIAMOND
  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: diamond
    filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
    weight: 0.15

  # Alignment member 2: MMseqs2
  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: mmseqs2
    filepath: predictions/cafa3/mmseqs2/predictions_MFO_mmseqs2.csv
    weight: 0.10
```

## Troubleshooting

- `ValueError: <member>: logits dim <n> != id2label len <m>`: the neural member's label map does not match the
  model's output. Use the dataset configuration the model was trained with (e.g. `+dataset.support_threshold=50`) and
  check `id2label` / `dataset.label_map_path`.
- `AssertionError: Model file not found: <load_dir>/<filename>`: check `load_dir` and `filename` in the member config;
  the neural model must be trained first.
- `FileNotFoundError: FilePredictionEnsembleMember: '<path>' does not exist.` or
  `ValueError: File '<path>' must contain columns {...}, missing=...`: check `filepath` and that the file has the
  columns `protein_id`, `go_term_id` and `score`, with GO IDs in the form `GO:0003677`.
- A protein that a member did not score gets 0 from that member, so all members should cover the same test proteins.
