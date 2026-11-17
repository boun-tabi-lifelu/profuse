# Homology Combinations and Seed Ensembles

This guide shows how to build four variants of a trained model from its prediction files with profuse's ensemble
module:

| Variant | What it computes | Combiner |
|---|---|---|
| **+WS** (weighted sum) | `alpha * DIAMOND + (1 - alpha) * model`, per GO aspect (DeepGOPlus) | `WeightedSumCombiner` + `AlphaWeightResolver` |
| **+LD** (label diffusion) | the model's scores diffused over a DIAMOND homology graph (S2F, as in SPROF-GO) | `LabelDiffusionCombiner` |
| **5-seed ensemble** | the mean of the five seeds' scores | `WeightedSumCombiner` |
| **5-seed ensemble + WS / + LD** | the 5-seed ensemble combined with homology as above | both, see below |

All of them run on existing predictions, so nothing is retrained. Each member is a `FilePredictionEnsembleMember`
that reads a `protein_id,go_term_id,score` CSV, and an `EnsembleModel` combines the members for each protein.
[Training Ensemble Models](ensemble_training.md) describes the module itself: members, label-space policies, weight
resolvers and combiners.

## Inputs

You need, for each GO aspect:

1. **Model predictions**, one CSV per seed, e.g. from `python -m profuse.inference` (see
   [Neural Model Training](neural_model_training.md)). Each file sits next to its label map,
   `<prediction>.go_terms_to_ids.json`, which +LD uses as its label space.
2. **A DIAMOND baseline** trained on the reference proteins, and its predictions for the same queries (+WS only).
   The baseline's `work_dir` holds the DIAMOND database and `train_records.pkl`, and +LD uses it as its reference:

   ```bash
   # database from the training split (bit score x identity scoring is the default)
   python -m profuse.baseline mode=train_eval baseline=diamond \
       baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive \
       dataset=profuse-cafa5 dataset.aspect=MFO \
       baseline.work_dir=refs/diamond/MFO output_dir=refs/diamond/MFO/test_pred
   # predictions for your queries from that database
   python -m profuse.baseline mode=inference baseline=diamond \
       baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive \
       dataset.fasta_path=queries_MFO.fasta dataset.aspect=MFO \
       baseline.work_dir=refs/diamond/MFO output_dir=predictions/diamond
   ```

3. **The query proteins** as FASTA. +LD needs their sequences to build the homology graph.

The examples below use the Python API, which needs no dataset configuration. A Hydra version follows at the end.
They use these imports and a small helper that runs an ensemble over the queries in batches and saves the result:

```python
import pandas as pd
from profuse.data.dataset import ProteinDataset
from profuse.models.ensemble.base import (
    AlphaWeightResolver, BatchLocalLabelSpace, EnsembleModel, FilePredictionEnsembleMember,
    GlobalFixedLabelSpace, LabelDiffusionCombiner, WeightedSumCombiner,
)
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.label_diffusion import LabelDiffusionBaseline
from profuse.models.schema.inputs import BatchProteinInput


def run(model, fasta, out_csv, batch_size=128):
    seqs = ProteinDataset.load_sequences(fasta)          # {protein_id: sequence}
    ids = list(seqs)
    batches = [BatchProteinInput(sequences=[seqs[p] for p in ids[i:i + batch_size]],
                                 protein_ids=ids[i:i + batch_size])
               for i in range(0, len(ids), batch_size)]
    triples = model.predict_loader(batches)
    rows = [(t.protein_id, t.go_term_id, t.score) for t in triples]
    pd.DataFrame(rows, columns=["protein_id", "go_term_id", "score"]).to_csv(out_csv, index=False)
```

`model.predict_loader` keeps every positive score. Apply your evaluator's input threshold, if any, when you score
the file.

## Single model + WS

DeepGOPlus combines a CNN with DIAMOND by a weighted sum whose weight depends on the GO aspect. The members must be
named `diamond` and `cnn`, the names the weight map refers to:

```python
ALPHA = {"diamond": {"MFO": 0.55, "BPO": 0.59, "CCO": 0.46},    # DeepGOPlus' published weights
         "cnn":     {"MFO": 0.45, "BPO": 0.41, "CCO": 0.54}}

aspect = "MFO"
model = EnsembleModel(
    [FilePredictionEnsembleMember(name="diamond", filepath="predictions/diamond/predictions_MFO_diamond.csv"),
     FilePredictionEnsembleMember(name="cnn", filepath="predictions/model_seed1/predictions_MFO.csv")],
    combiner=WeightedSumCombiner(normalize_weights=False,
                                 weight_resolver=AlphaWeightResolver(ALPHA, default_aspect=aspect)),
    label_space=BatchLocalLabelSpace(),
)
run(model, "queries_MFO.fasta", "predictions/model_seed1_ws/predictions_MFO.csv")
```

- `normalize_weights=False` keeps the sum unnormalised. The two weights add up to one in every aspect anyway.
- `BatchLocalLabelSpace` takes the union of the members' terms. A term only DIAMOND predicts keeps `alpha * DIAMOND`,
  and a term only the model predicts keeps `(1 - alpha) * model`. A missing score counts as 0.
- The sum is computed per protein, so the batch size does not change any score.

## Single model + LD

Label diffusion (SPROF-GO) builds a graph over the query proteins and the reference proteins they hit. Edges are
DIAMOND hits weighted by sequence identity, and reference proteins hit above `identity_cutoff` become seeds that carry
their annotations. It then solves `F = (I + lamda * L)^-1 [Y_seeds; prior]`, with the model's scores as the prior of
the queries. The label space is the model's own, so pass its label map:

```python
aspect = "MFO"
prior = "predictions/model_seed1/predictions_MFO.csv"
aligner = DiamondBaseline(
    work_dir="refs/diamond/MFO", db_basename="database",       # the DIAMOND baseline's reference
    k=300, sensitivity="sensitive", evalue_threshold=0.001,     # and its search settings
)
diffusion = LabelDiffusionBaseline(aligner=aligner, lamda=1.0, identity_cutoff=0.1)
model = EnsembleModel(
    [FilePredictionEnsembleMember(name="model", filepath=prior)],
    combiner=LabelDiffusionCombiner(diffusion=diffusion, num_threads=8),
    label_space=GlobalFixedLabelSpace(prior.replace(".csv", ".go_terms_to_ids.json"), dtype="float64"),
)
run(model, "queries_MFO.fasta", "predictions/model_seed1_ld/predictions_MFO.csv")
```

- **Batching.** The diffusion is transductive: queries diffused together are also graph nodes and pass scores to one
  another. `predict_loader` (used by `run` and by `profuse.ensemble`) therefore collects all queries, whatever the
  batch size, and the combiner diffuses them in chunks of `batch_size` queries: 5,000 by default, the cap of
  SPROF-GO's predictions and of `LabelDiffusionBaseline`; `batch_size=None` diffuses all at once. `model.predict` on a
  single batch diffuses that batch only.
- **Search.** The aligner runs the seed search and the graph search with its own settings. With the DIAMOND
  baseline's settings (above), +LD and +WS use the same hits. SPROF-GO's settings are `k=25,
  sensitivity="very-sensitive"` over the training and validation proteins (`ensemble_combiner/sprofgo.yaml`). Any
  alignment baseline can be the aligner: DIAMOND, MMseqs2, BLAST or Foldseek. Foldseek reads the query structures
  from its `query_input_dir` (`<protein_id><structure_suffix>`); the others need the query sequences.
- **Label space.** `LabelDiffusionCombiner` needs a `GlobalFixedLabelSpace`, and seed annotations outside it are
  dropped. `dtype="float64"` keeps the prior's scores exact, as `LabelDiffusionBaseline` reads them; the combiner's
  output is float64 in any case.
- A query without hits keeps its prior. With a sequence aligner, a query without a sequence also keeps its prior (with
  a warning), and an error is raised if no query has one.
- The reference directory is only read; the temporary graph database goes to the system temp directory, or to
  `LabelDiffusionBaseline(tmp_dir=...)`.
- The `diamond` executable must be on `PATH`, or pass its location as `diamond_exe=` to `DiamondBaseline`.

## 5-seed ensemble

The ensemble is the mean of the seeds' scores. A seed that did not score a (protein, term) pair counts as 0:

```python
seeds = [f"predictions/model_seed{s}/predictions_MFO.csv" for s in range(1, 6)]
model = EnsembleModel(
    [FilePredictionEnsembleMember(name=f"s{s}", filepath=f) for s, f in enumerate(seeds, 1)],
    combiner=WeightedSumCombiner(normalize_weights=True),     # weight 1 each: the mean
    label_space=BatchLocalLabelSpace(),
)
run(model, "queries_MFO.fasta", "predictions/model_e5/predictions_MFO.csv")
```

To average different models with one weight per model, average each model's seeds first. Then combine the resulting
files the same way, or give each seed member the weight `1 / n_seeds`.

## 5-seed ensemble + WS

Both the mean and the weighted sum are linear, so the weighted sum of the 5-seed ensemble equals the mean of the five
single-seed +WS predictions. Build it in two steps: save the 5-seed ensemble (above), then use it as the `cnn` member
of the +WS recipe:

```python
model = EnsembleModel(
    [FilePredictionEnsembleMember(name="diamond", filepath="predictions/diamond/predictions_MFO_diamond.csv"),
     FilePredictionEnsembleMember(name="cnn", filepath="predictions/model_e5/predictions_MFO.csv")],
    combiner=WeightedSumCombiner(normalize_weights=False,
                                 weight_resolver=AlphaWeightResolver(ALPHA, default_aspect="MFO")),
    label_space=BatchLocalLabelSpace(),
)
run(model, "queries_MFO.fasta", "predictions/model_e5_ws/predictions_MFO.csv")
```

You can also do it in one step: give `AlphaWeightResolver` the `diamond` entry and an entry `(1 - alpha) / 5` for
each seed member (members missing from the map keep their base weight).

## 5-seed ensemble + LD

`LabelDiffusionCombiner` uses the weighted mean of its members as the prior. With the five seeds as members, it
diffuses the 5-seed ensemble in one run:

```python
model = EnsembleModel(
    [FilePredictionEnsembleMember(name=f"s{s}", filepath=f) for s, f in enumerate(seeds, 1)],
    combiner=LabelDiffusionCombiner(diffusion=diffusion, num_threads=8),   # prior: the mean of the seeds
    label_space=GlobalFixedLabelSpace(seeds[0].replace(".csv", ".go_terms_to_ids.json"), dtype="float64"),
)
run(model, "queries_MFO.fasta", "predictions/model_e5_ld/predictions_MFO.csv")
```

The diffusion is linear in the prior (`F = K_seeds Y_seeds + K_queries prior` for a fixed graph). So this equals the
mean of the five single-seed +LD predictions (up to floating-point rounding), provided they were diffused with the
same queries, the same `batch_size` and the same label map. You can therefore also average existing single-seed +LD files with the 5-seed ensemble recipe. All
seeds of one model share its label map.

## Hydra configuration

The same ensembles run from `python -m profuse.ensemble`. Put the members in a config under
`experiments/configs/ensemble_members/` (on the Hydra search path) and select a combiner:

```yaml
# experiments/configs/ensemble_members/model_seed1_ws.yaml
members:
  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: diamond
    filepath: predictions/diamond/predictions_MFO_diamond.csv
  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: cnn
    filepath: predictions/model_seed1/predictions_MFO.csv
```

`model_seed1.yaml` is the same with only the `cnn` member (any name), and a seed ensemble lists the five seed files.

```bash
# + WS (DeepGOPlus weights; ensemble_combiner=weighted_sum gives the plain mean for seed ensembles)
python -m profuse.ensemble ensemble_members=model_seed1_ws ensemble_combiner=deepgoplus \
    dataset=profuse-cafa5 dataset.aspect=MFO \
    inference.source=fasta inference.fasta_path=queries_MFO.fasta \
    exp_name=model_seed1_ws output_dir=predictions/model_seed1_ws

# + LD (SPROF-GO combiner with the DIAMOND baseline's search; all queries are collected and
# diffused in chunks of ensemble_combiner.combiner.batch_size, 5000)
python -m profuse.ensemble ensemble_members=model_seed1 ensemble_combiner=sprofgo \
    ensemble_combiner.reference_dir=refs/diamond/MFO \
    ensemble_combiner.label_map=predictions/model_seed1/predictions_MFO.go_terms_to_ids.json \
    ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
    dataset=profuse-cafa5 dataset.aspect=MFO \
    inference.source=fasta inference.fasta_path=queries_MFO.fasta \
    exp_name=model_seed1_ld output_dir=predictions/model_seed1_ld
```

The output is `<output_dir>/predictions_<aspect>_<exp_name>.csv`. `ensemble.py` sets up the `dataset`'s test split
even when the queries come from FASTA, so give it a dataset that exists locally, such as the one the members were
trained on.

## Settings used in the profuse paper

| | +WS | +LD |
|---|---|---|
| Homology search | DIAMOND baseline: sensitive, `k=300`, E-value 1e-3, training proteins | the same search |
| Scores | bit score x identity per hit; `alpha` = 0.59 (BPO), 0.46 (CCO), 0.55 (MFO) for DIAMOND | `lamda=1`, seeds above 10% identity, identity-weighted graph |
| Label space | the model's: DIAMOND restricted to the `min10` label space, then the union of the members' terms | the model's label map |
| Batching | any | all queries of an aspect in one graph (fewer than 5,000 per aspect) |

The 5-seed ensembles are the mean of the five seeds' predictions (a missing pair counts as 0). Their +WS and +LD
combine that mean with homology as above.
