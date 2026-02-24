# Dataset Creation Tutorial

This tutorial covers dataset creation with all supported approaches:
- `profuse create-dataset` (CLI)
- `python -m profuse.create_dataset` (Hydra)
- `python -m profuse.data_pipeline` (dataset + split pipeline)
- Python API (`DatasetCreator`)

## Output structure

Datasets are stored under:

```text
${PROFUSE_DATA_DIR or ./data}/benchmarks/<dataset_name>/
```

Typical outputs:
- `dataset.json` / `dataset.parquet` / `dataset.h5` / `dataset.lmdb`
- `metadata.json`
- `statistics.txt`

## 1) CLI approach (`profuse create-dataset`)

### Minimal sequence dataset

```bash
profuse create-dataset \
  --name exp_seq_only \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI
```

### GOA-based dataset

```bash
profuse create-dataset \
  --name cafa5_goa_filtered \
  --goa-version 2023-12-04 \
  --seq-sources current-swissprot,cafa5 \
  --filter-cafa5 \
  --go-version 2024-11-03
```

### Structure-aware dataset

```bash
profuse create-dataset \
  --name pdb_dataset \
  --uniprot-version 2024_04 \
  --structure-source pdb \
  --download-structures \
  --structure-format mmcif \
  --max-workers 16
```

### Useful options

- `--go-strategy remove|replace|keep`: obsolete GO-term handling
- `--disable-propagation`: disable GO propagation (enabled by default)
- `--support-threshold <int>`: prune low-support terms
- `--output-format json|parquet|hdf5|lmdb`

## 2) Hydra approach (`python -m profuse.create_dataset`)

Hydra uses:
- Base config: `profuse/conf/create_dataset.yaml`
- Dataset-creation group: `profuse/conf/dataset_creation/` and `experiments/configs/dataset_creation/`

### Run built-in experiment presets

```bash
python -m profuse.create_dataset dataset_creation=cafa5
python -m profuse.create_dataset dataset_creation=blastknn
python -m profuse.create_dataset dataset_creation=cafa6
```

### Override on the command line

```bash
python -m profuse.create_dataset \
  dataset_creation=cafa5 \
  processing.max_workers=16 \
  output.format=parquet \
  'dataset_creation.filtering.evidence_codes=[EXP,IDA,IPI]'
```

### Create your own preset

Create `experiments/configs/dataset_creation/my_dataset.yaml` and run:

```bash
python -m profuse.create_dataset dataset_creation=my_dataset
```

## 3) End-to-end pipeline (`python -m profuse.data_pipeline`)

Use a pipeline config to create datasets and then create splits in one run.

### Example pipelines

```bash
python -m profuse.data_pipeline pipeline=cafa5
python -m profuse.data_pipeline pipeline=blastknn
python -m profuse.data_pipeline pipeline=cafa6
```

Pipeline configs live in `experiments/configs/pipeline/` and compose:
- a dataset-creation preset
- a split-creation preset

## 4) Python API approach

Use `DatasetCreator` directly when embedding ProFuSE in your own code.

```python
from omegaconf import OmegaConf
from profuse.create_dataset import DatasetCreator

# Minimal self-contained config for DatasetCreator
cfg = OmegaConf.create(
    {
        "name": "toy_dataset",
        "description": "Toy example",
        "dataset_type": "custom",
        "sources": {"go": {"versions": []}, "seq_sources": []},
        "filtering": {"evidence_codes": ["EXP", "IDA"], "support_threshold": None},
        "datasets": [{"name": "toy_dataset", "goa_version": "2024-01-01"}],
        "quality_control": {
            "check_sequence_completeness": True,
            "check_annotation_consistency": False,
            "remove_duplicates": True,
            "validate_go_terms": False,
        },
        "output": {
            "data_dir": "./data",
            "format": "json",
            "save_statistics": True,
            "save_metadata": True,
        },
        "processing": {"max_workers": 4},
    }
)

creator = DatasetCreator(cfg)
datasets = creator.create_datasets()
print(f"Created {len(datasets)} datasets")
```

## Recommended practice

1. Start with CLI for quick validation.
2. Move to Hydra presets for reproducible experiments.
3. Use pipeline presets for benchmark-style dataset+split generation.
4. Use Python API for custom orchestration in larger projects.
