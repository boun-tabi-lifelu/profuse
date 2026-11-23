# Installation Guide

## Python environment

profuse requires Python 3.10+.

Example with conda:

```bash
conda create -n profuse-env python=3.10
conda activate profuse-env
```

## Install profuse

### From source

```bash
git clone https://github.com/boun-tabi-lifelu/profuse
cd profuse
pip install -e .
```

### From PyPI

```bash
pip install profuse
```

### Optional dependency groups

```bash
pip install -e ".[training]"  # PyTorch Lightning, wandb, graphein
pip install -e ".[hf]"        # HuggingFace stack
pip install -e ".[docs]"      # Sphinx docs build
pip install -e ".[dev]"       # test/dev extras
```

## External tools (workflow-dependent)

Each workflow needs only its own tools:
- `cd-hit` (sequence-similarity splits)
- `foldseek` (structural-similarity splits)
- `blastp`, `diamond`, `mmseqs` (baseline models)

Conda example:

```bash
conda install -c bioconda -c conda-forge cd-hit foldseek blast diamond mmseqs2
```

## Environment variables

Optional:

```bash
export PROFUSE_DATA_DIR=/absolute/path/to/data
export PROFUSE_OUTPUT_DIR=/absolute/path/to/outputs
```

If unset, profuse falls back to defaults from `profuse/conf/env/default.yaml`.

## Verify installation

```bash
profuse --help
profuse benchmark --help
```

## Documentation build (Sphinx)

```bash
pip install -e ".[docs]"
sphinx-build -b html docs/source docs/_build/html
```

Open `docs/_build/html/index.html` in your browser.
