# Training Neural Models

This tutorial provides an in-depth guide to training deep learning models for protein function prediction using ProFuSE. We cover two complementary approaches:

- **DeepGOPlus** — A CNN-based model that operates on raw protein sequences (one-hot encoded amino acids).
- **PO2GO** — A multi-modal model that fuses protein language model (PLM) embeddings with GO-term embeddings, enabling GO-aware predictions through a learned encoding of the Gene Ontology.

We also introduce the **support threshold** mechanism for label-space pruning, which is shared by both approaches.

## Overview

Neural models in ProFuSE leverage pre-trained protein language models (PLMs) to create rich sequence representations, which are then processed through task-specific architectures to predict GO terms.

### Why Neural Models?

**Advantages over alignment-based methods**:
- Learn complex patterns beyond sequence similarity
- Capture structural and functional motifs
- Better generalization to remote homologs
- Can predict for proteins with no close homologs

**Challenges**:
- Require significant computational resources (GPU recommended)
- Longer training times
- More complex hyperparameter tuning
- Large label spaces (thousands of GO terms)

## Architecture Overview

### DeepGOPlus Architecture

```
┌────────────────────────┐
│  Protein Sequence      │
│  "MKVLWAALLV..."       │
└──────────┬─────────────┘
           │
           ↓
┌────────────────────────┐
│ Protein Language Model │  → Pre-trained ESM, ProtT5, etc.
│ (Feature Extraction)   │    Converts sequence to embeddings
└──────────┬─────────────┘
           │
           ↓
┌────────────────────────┐
│ Sequence Embedding     │  → [B, L, D] tensor
│ B=batch, L=length,     │    Rich contextual representation
│ D=embedding_dim        │
└──────────┬─────────────┘
           │
           ↓
┌────────────────────────┐
│ Pooling Layer          │  → Mean/Max pooling: [B, L, D] → [B, D]
│                        │    Creates fixed-size representation
└──────────┬─────────────┘
           │
           ↓
┌────────────────────────┐
│ MLP Layers             │  → Stack of fully connected layers
│ (Linear + ReLU +       │    with dropout regularization
│  Dropout)              │
└──────────┬─────────────┘
           │
           ↓
┌────────────────────────┐
│ Output Layer           │  → Linear projection to GO term space
│ [B, D] → [B, num_GO]   │    One score per GO term
└──────────┬─────────────┘
           │
           ↓
┌────────────────────────┐
│ Sigmoid Activation     │  → Multi-label probability
│ per GO term            │    Each term [0, 1] independently
└────────────────────────┘
```

### Key Components

**1. Train.py** (`profuse/train.py`)
- Main training orchestrator
- Handles model initialization, training loop, checkpointing
- Integrates with PyTorch Lightning for distributed training
- Saves predictions and models

**2. DeepGOPlus Model** (`profuse/models/sequential/deepgoplus.py`)
- Multi-kernel CNN encoder with one-hot amino acid input
- Dropout for regularization
- Sigmoid output for multi-label classification

**3. PO2GO Model** (`profuse/models/sequential/po2go.py`)
- Multi-modal fusion of protein and GO-term embeddings
- Supports interchangeable GO encoders (Simple, Transformer, Pretrained, SBert)
- LatentFusion with batch-normalised MLP for cross-modal interaction

**4. GO Featurizer** (`profuse/features/go_featurizer.py`)
- `OneHotGOFeaturizer`: maps GO term strings to integer indices via `term2id`
- `term2id` mapping injected at runtime from the dataset manager

**5. Protein DataModule** (`profuse/data/modules/datamodule.py`)
- Loads and preprocesses datasets
- Handles train/val/test splits
- Manages batch creation and augmentation
- Passes support_threshold to ProteinDatasetManager for filtering

**6. Protein Features** (`profuse/features/`)
- Manages pre-computed embeddings (ESM-2, ProtT5)
- Embedding archive and registry for efficient loading
- Featurizer for handling variable-length sequences

### PO2GO Architecture

PO2GO fuses two modalities — a protein sequence (processed by ESM-2) and a set of candidate GO terms (processed by a learned GO encoder) — through a **LatentFusion** module:

```
Protein branch:                                   GO branch:
┌─────────────────────┐                   ┌──────────────────────────┐
│ Protein Sequence    │                   │ Candidate GO terms       │
│ "MKVLWAALLV..."     │                   │ ["GO:0003677", ...]      │
└─────────┬───────────┘                   └─────────┬────────────────┘
          │                                         │
          ↓                                         ↓
┌─────────────────────┐                   ┌──────────────────────────┐
│ ESM-2 Encoder (8M)  │                   │ OneHotGOFeaturizer       │
│ (frozen by default) │                   │  term → integer index    │
└─────────┬───────────┘                   └─────────┬────────────────┘
          │                                         │
          ↓                                         ↓
┌─────────────────────┐                   ┌──────────────────────────┐
│ Mean Pooling        │                   │ GO Encoder               │
│ [B,L,320] → [B,320] │                   │  • SimpleGOEncoder (emb) │
└─────────┬───────────┘                   │  • TransformerGOEncoder  │
          │                               └─────────┬────────────────┘
          │                                         │
          └───────────────┬─────────────────────────┘
                          │
                          ↓
             ┌────────────────────────┐
             │ LatentFusion           │
             │ protein_proj + go_proj │ → shared latent dim
             │ element-wise multiply  │ → cross-modal interaction
             │ joint MLP + BatchNorm  │ → non-linear mixing
             └────────────┬───────────┘
                          │
                          ↓
             ┌────────────────────────┐
             │ FunctionPredictionHead │
             │ Linear → Sigmoid      │ → per-GO-term probabilities
             └────────────────────────┘
```

**GO Encoder variants for PO2GO**:

| Variant | Config | GO Encoder | Description |
|---------|--------|------------|-------------|
| PO2GO OneHot | `po2go_onehot` | `SimpleGOEncoder` | Embedding lookup — each GO term gets an independent, learned vector |
| PO2GO Transformer | `po2go_transformer` | `TransformerGOEncoder` | Embedding + self-attention — GO terms attend to each other for contextualised representations |


## Support Threshold Mechanism

### What is Support Threshold?

**Support** = number of training proteins annotated with a GO term

Support threshold filtering prunes GO terms with fewer than N training examples:

```python
support_threshold = 50  # Minimum 50 proteins per GO term

# Before filtering: Tens of thousands of GO terms in full ontology
# After filtering (s50): Significantly reduced (typically 10-20% of original)
```

### Why Use Support Threshold?

**Problem**: GO ontology contains tens of thousands of terms
- Many terms have very few training examples (< 10 proteins)
- Models struggle to learn from sparse labels
- Causes overfitting and poor generalization
- Increases computational cost

**Solution**: Filter to well-supported terms
- Improves model performance on frequent terms
- Reduces output dimension dramatically
- Faster training and inference
- Better calibrated predictions

### Support Threshold in Practice

#### Dataset Configuration with Filtering

The base CAFA3 configuration is in `profuse/conf/dataset/cafa3.yaml`:

```yaml
source: benchmark
format: benchmark
aspect: MFO
dataset_name: cafa3
batch_size: 128
num_workers: 4
pin_memory: true
persistent_workers: true
embedding_name: esm2_t33_650M_UR50D
precomputed: true
```

**To add support threshold filtering**, use Hydra's override syntax:

```bash
python profuse/train.py \
    dataset=cafa3 \
    +dataset.support_threshold=50  # Add support_threshold parameter
```

This filters GO terms with fewer than 50 training proteins without creating a separate config file.

#### How Filtering Works

The filtering is implemented in `profuse/data/dataset_manager.py` (lines 208-211) and uses methods from `profuse/data/dataset.py`:

```python
# In ProteinDatasetManager.setup() (dataset_manager.py)

if self.support_threshold is not None:
    logger.info(f"Pruning low-support GO terms (protein-level support ≥ {self.support_threshold})...")
    
    # Call prune_go_terms_by_support from dataset.py (lines 830-875)
    self.dataset, stats_prune = self.dataset.prune_go_terms_by_support(
        min_support=self.support_threshold, 
        inplace=True
    )
    
    logger.info(f"Removed {stats_prune['removed_terms']} terms; kept {stats_prune['kept_terms']} terms")
```

**The `prune_go_terms_by_support` method** (from `dataset.py`):

1. **Computes protein-level support** for each GO term (a protein contributes at most 1 count)
2. **Filters annotations** by keeping only GO terms with `support >= min_support`
3. **Returns statistics** about removed and kept terms

This happens **after propagation** (so support reflects the full propagated annotation space) and **before aspect filtering**.

### Choosing Support Threshold

Common thresholds:

- **No threshold** (`support_threshold=null`): All GO terms
  - Pros: Complete coverage, no information loss
  - Cons: Very large output space, sparse labels, slower training
  - Use when: You need predictions for rare GO terms

- **s30** (`support_threshold=30`): Moderate pruning
  - Result: Moderately-sized label space
  - Balance between coverage and sparsity

- **s50** (`support_threshold=50`): Strong pruning
  - Result: Significantly reduced label space (typically 10-20% of full ontology)
  - Pros: Better model performance, faster training
  - Cons: Miss rare but important GO terms
  - **Recommended** for most experiments

- **s100** (`support_threshold=100`): Very aggressive
  - Result: Small label space (typically <10% of full ontology)
  - Use when: Extreme computational constraints

## Example 1: DeepGOPlus with Support Threshold (s50)

### Complete Script Walkthrough

```bash
#!/bin/bash

# Stop on errors
set -euo pipefail

# Navigate to project directory
cd ~/profuse

# Update dependencies
python -m pip install -U pip
pip install -e .

# Set environment variables
export PROFUSE_DATA_DIR=~/profuse/profuse_data/
export HF_HUB_REPO_PREFIX=your_username/

# Create temporary directory
export TMPDIR=/tmp/profuse_tmp_$$
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "Training DeepGOPlus (s50) - MFO"
echo "========================================"

# Main training command
python profuse/train.py \
    model=deepgoplus \
    dataset=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    exp_name=deepgoplus_onehot_cafa3_bce_s50_mfo \
    trainer.max_epochs=20 \
    dataset.batch_size=128 \
    +dataset.support_threshold=50 \
    output_dir=predictions/cafa3/deepgoplus_s50 \
    logger.offline=True

# Benchmark results
echo "Evaluating predictions..."
profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_s50/predictions_MFO_s50.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_s50/mfo/
```

### Command Line Parameters Explained

#### Dataset Configuration

```yaml
dataset=cafa3
```
- Loads base CAFA3 dataset configuration
- Default config: `profuse/conf/dataset/cafa3.yaml`

```yaml
+dataset.support_threshold=50
```
- **`+` prefix**: Adds new parameter to config (Hydra syntax)
- Filters GO terms with < 50 training examples
- Significantly reduces label space size

```yaml
dataset.aspect=MFO
```
- Train on Molecular Function Ontology
- Options: MFO, BPO, CCO

```yaml
dataset.go_obo_path=go.obo
```
- Path to GO ontology file (OBO format)
- Used for propagation and aspect assignment
- Will be downloaded automatically if not found

```yaml
dataset.batch_size=128
```
- Number of proteins per training batch
- **Tuning**:
  - Larger batches: More stable gradients, faster training
  - Smaller batches: Lower memory usage, better generalization
  - Typical range: 64-256

#### Model Configuration

```yaml
model=deepgoplus
```
- Loads DeepGOPlus model architecture
- Config: `profuse/conf/model/deepgoplus.yaml`
- Uses default hyperparameters (lr=0.001, weight_decay=0.0001, dropout=0.3)
- See "Model Configuration Deep Dive" section below for customization options

#### Trainer Configuration

```yaml
trainer.max_epochs=20
```
- Maximum training epochs
- DeepGOPlus typically converges in 15-25 epochs
- Default trainer settings automatically enable:
  - GPU acceleration (if available)
  - Checkpointing (saves best model based on val/fmax)
  - Early stopping (patience=5)
  - Progress bar and logging

#### Logging and Output Configuration

```yaml
exp_name=deepgoplus_onehot_cafa3_bce_s50_mfo
```
- Experiment name for tracking and logging
- Descriptive format: `{model}_{encoding}_{dataset}_{loss}_{threshold}_{aspect}`
- Helps identify experiments in W&B and file system

```yaml
output_dir=predictions/cafa3/deepgoplus_s50
```
- Output directory for predictions and checkpoints
- Models automatically saved to `output_dir/checkpoints/`
- Predictions saved to `output_dir/` after inference

```yaml
logger.offline=True
```
- Weights & Biases offline logging mode
- Logs stored locally, can sync later with `wandb sync`
- Use `logger.offline=False` for live syncing to W&B servers

**Note**: The training script automatically generates predictions on the test set after training completes. The predictions are saved to `output_dir/predictions_MFO_s50.csv` and can be directly used with the benchmark command shown in the script.

### Understanding Training Flow

#### Phase 1: Data Loading and Preprocessing

```python
# In train.py

# 1. Initialize data module
datamodule = ProteinDataModule(
    dataset_name="cafa3",
    aspect="MFO",
    support_threshold=50,  # Filter GO terms
    batch_size=128,
    num_workers=4
)

# 2. Setup datasets
datamodule.setup(stage="fit")

# Key outputs:
# - train_dataset: Training proteins with filtered GO terms
# - val_dataset: Validation split
# - mgr.go_terms_to_ids: {GO term: index} mapping for filtered terms
# - mgr.id_mapping(): {index: GO term} reverse mapping
```

#### Phase 2: Model Initialization

```python
# In train.py

# 1. Get number of labels from filtered dataset
num_labels = len(datamodule.mgr.go_terms_to_ids)  # Depends on support_threshold

# 2. DeepGOPlus is initialized via config (not directly)
# The model uses a CNN encoder, not MLP with embeddings
model = DeepGOPlus(
    protein_encoder=ProteinCNNEncoderConfig(
        in_channels=23,        # One-hot amino acid encoding (20 AA + 3 special)
        nb_filters=512,        # Number of CNN filters
        max_kernel=129,        # Kernel sizes from 8 to 128
    ),
    head=FunctionHeadConfig(
        input_dim=8192,        # CNN output dimension
        output_dim=num_labels, # Number of filtered GO terms
        hidden_dims=[],        # Direct classification (no MLP)
    ),
    featuriser=ProteinFeaturizerConfig(
        mode="sequence",
        seq_cfg=SequenceConfig(amino_acid_one_hot=True)
    )
)

# Architecture summary:
# Input: Protein sequence (variable length)
# Featurizer: One-hot encoding → [batch_size, seq_len, 23]
# CNN Encoder: Multi-kernel 1D convolutions → [batch_size, 8192]
# Prediction Head: Linear layer → [batch_size, num_labels]
# Output: Sigmoid activation → [batch_size, num_labels] probabilities
```

#### Phase 3: Training Loop

```python
# In train.py using PyTorch Lightning

trainer = pl.Trainer(
    max_epochs=20,
    accelerator="gpu",
    devices=1,
    callbacks=[
        ModelCheckpoint(
            monitor="val/fmax",
            save_top_k=1,
            mode="max"
        ),
        EarlyStopping(
            monitor="val/fmax",
            patience=5,
            mode="max"
        )
    ]
)

# Training loop (per epoch)
for epoch in range(max_epochs):
    # Training phase
    model.train()
    for batch in train_dataloader:
        # 1. Forward pass
        sequences = batch["sequence"]     # Variable length protein sequences
        labels = batch["labels"]          # [batch_size, num_labels] binary matrix
        
        logits = model(sequences)         # [batch_size, num_labels]
        probs = torch.sigmoid(logits)     # [batch_size, num_labels]
        
        # 2. Compute loss
        loss = F.binary_cross_entropy(probs, labels)
        
        # 3. Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Validation phase
    model.eval()
    with torch.no_grad():
        for batch in val_dataloader:
            sequences = batch["sequence"]
            labels = batch["labels"]
            
            probs = model(sequences)
            
            # Compute metrics
            fmax = compute_fmax(probs, labels)
            aupr = compute_aupr(probs, labels)
    
    # Checkpoint if validation improved
    if val_fmax > best_fmax:
        save_checkpoint(model, f"models/cafa3/MFO/deepgoplus_s50/best.ckpt")
```

**What happens during training**:
1. **Forward pass**: Embeddings → MLP → Sigmoid probabilities
2. **Loss computation**: Binary cross-entropy (multi-label)
3. **Backward pass**: Gradient computation and parameter updates
4. **Validation**: Compute Fmax/AUPR on held-out set
5. **Checkpointing**: Save model if validation improves

#### Phase 4: Prediction Generation

Predictions are automatically generated on the test set after training completes (when `test: true` in config):

```python
# In train.py (automatic after training)

if cfg.get("test"):
    # 1. Load best checkpoint
    ckpt_path = cfg.get("ckpt_path") or trainer.checkpoint_callback.best_model_path or None
    
    # 2. Setup test data (with same support_threshold!)
    loader.setup(stage="test")
    dataloader = loader.test_dataloader()
    
    # 3. Generate predictions using trainer.predict()
    predictions = trainer.predict(
        model=lightning_module,
        dataloaders=dataloader,
        ckpt_path=ckpt_path,
        weights_only=False
    )
    
    # 4. Save to CSV with automatic filename
    output_dir = Path(cfg.get("output_dir") or trainer.checkpoint_callback.dirpath)
    aspect = cfg.dataset.get("aspect", "MFO")
    model_name = cfg.get("exp_name", "model")
    
    csv_path = save_predictions_to_csv(
        predictions,
        output_dir,
        loader.mgr.go_terms_to_ids,
        filename=f"predictions_{aspect}_{model_name}.csv"
    )
```

**Output format** (`predictions_MFO_s50.csv`):
```text
protein_id,go_term,score
T99990000043,GO:0003677,0.92
T99990000043,GO:0003824,0.85
T99990000043,GO:0016787,0.73
...
```

### Model Configuration Deep Dive

#### DeepGOPlus Config (`profuse/conf/model/deepgoplus.yaml`)

```yaml
_target_: profuse.models.base_model.BaseModel

protein_encoder:
  _target_: profuse.models.encoders.sequence.cnn.ProteinCNNEncoder
  in_channels: 23         # One-hot amino acid encoding
  nb_filters: 512         # Number of CNN filters
  max_kernel: 129         # Maximum kernel size
  initializer: glorot_normal

pooling: null             # No additional pooling layer

heads:
  - _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
    input_dim: 8192       # CNN encoder output dimension
    output_dim: ${dataset.num_classes}  # Dynamic based on filtered labels
    hidden_dims: []       # Direct classification (no hidden layers)

go_encoder: null
fusion: null

featuriser:
  _target_: profuse.features.featurizer.ProteinFeaturizer
  cfg:
    _target_: profuse.features.featurizer.ProteinFeaturizerConfig
    mode: sequence
    device: ${trainer.accelerator}
    seq_cfg:
      _target_: profuse.features.featurizer.SequenceConfig
      amino_acid_one_hot: true
      max_seq_len: 2000
      use_positional_encoding: false

task_transform: null
```

**Key architectural choices**:

**CNN Architecture**:
- Multi-kernel 1D convolutions (kernel sizes 8 to 128)
- 512 filters per kernel size
- Max pooling after convolutions
- Output: Fixed-size representation regardless of sequence length

**Input Encoding** (`amino_acid_one_hot: true`):
- One-hot encoding of amino acids
- 23 channels (20 standard amino acids + 3 special tokens)
- No pre-trained embeddings required

**Prediction Head** (`hidden_dims: []`):
- Direct linear projection from CNN output to GO terms
- No additional hidden layers
- Faster training and inference
- Alternative: Add `hidden_dims: [1024, 512]` for deeper head

## Example 2: DeepGOPlus Vanilla (No Filtering)

Training without support threshold uses the full GO term space:

### Script Example

```bash
#!/bin/bash

set -euo pipefail
cd ~/profuse

echo "Training DeepGOPlus (Vanilla) - MFO"

python profuse/train.py \
    model=deepgoplus \
    dataset=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    exp_name=deepgoplus_onehot_cafa3_bce_vanilla_mfo \
    trainer.max_epochs=20 \
    dataset.batch_size=128 \
    output_dir=predictions/cafa3/deepgoplus_vanilla \
    logger.offline=True

# Evaluate (predictions automatically generated)
profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_vanilla/predictions_MFO_vanilla.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_vanilla/mfo/
```

**Key differences from s50**:
1. **No `+dataset.support_threshold`**: Uses all GO terms
2. **Larger output dimension**: Full ontology (significantly larger)
3. **Longer training time**: More parameters to optimize
4. **Potentially worse performance**: Many sparse labels

**When to use each**:
- **s50**: Most experiments, better performance, faster training
- **Vanilla**: Need complete GO coverage, rare term prediction important

## Multi-Aspect Training

Train all three GO aspects sequentially:

```bash
#!/bin/bash

set -euo pipefail

ASPECTS=("MFO" "BPO" "CCO")
SUPPORT_THRESHOLD=50

for ASPECT in "${ASPECTS[@]}"; do
    echo "========================================"
    echo "Training DeepGOPlus s50 - $ASPECT"
    echo "========================================"
    
    python profuse/train.py \
        model=deepgoplus \
        dataset=cafa3 \
        dataset.aspect=$ASPECT \
        dataset.go_obo_path=go.obo \
        +dataset.support_threshold=$SUPPORT_THRESHOLD \
        exp_name=deepgoplus_onehot_cafa3_bce_s${SUPPORT_THRESHOLD}_${ASPECT,,} \
        trainer.max_epochs=20 \
        dataset.batch_size=128 \
        output_dir=predictions/cafa3/deepgoplus_s${SUPPORT_THRESHOLD}/${ASPECT} \
        logger.offline=True
    
    # Evaluate (predictions automatically generated)
    profuse benchmark run cafa3 \
        predictions/cafa3/deepgoplus_s${SUPPORT_THRESHOLD}/${ASPECT}/predictions_${ASPECT}_s${SUPPORT_THRESHOLD}.csv \
        --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
        --save-dir results/cafa3/deepgoplus_s${SUPPORT_THRESHOLD}/${ASPECT,,}/
done
## Example 3: PO2GO with OneHot GO Encoder (s50)

PO2GO uses multi-modal fusion to combine protein and GO-term embeddings. The **OneHot variant** uses a `SimpleGOEncoder` (learnable embedding lookup).

### Complete Script Walkthrough

```bash
#!/bin/bash
set -euo pipefail
cd ~/profuse

pip install -e ".[training]"

export PROFUSE_DATA_DIR=~/profuse/profuse_data/
export TMPDIR=/tmp/profuse_tmp_$$
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

echo "Training PO2GO OneHot (s50) - MFO"

python profuse/train.py \
    model=po2go_onehot \
    dataset=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    exp_name=po2go_onehot_cafa3_bce_s50_mfo \
    trainer.max_epochs=20 \
    dataset.batch_size=128 \
    +dataset.support_threshold=50 \
    output_dir=predictions/cafa3/po2go_onehot_s50 \
    logger.offline=True

profuse benchmark run cafa3 \
    predictions/cafa3/po2go_onehot_s50/predictions_MFO_po2go_onehot_cafa3_bce_s50_mfo.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/po2go_onehot_s50/mfo/
```

### PO2GO OneHot Config Deep Dive

```yaml
# profuse/conf/model/po2go_onehot.yaml
_target_: profuse.models.sequential.po2go.PO2GO

protein_encoder:
  _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
  model: ESM-2-8M           # Frozen ESM-2 (320-dim output)
  finetune: false

pooling:
  _target_: profuse.models.pooling.base.ReducePooling
  reduce_fn: mean            # [B, L, 320] → [B, 320]

go_encoder:
  _target_: profuse.models.encoders.go.simple.SimpleGOEncoder
  num_embeddings: ${dataset.num_classes}    # Number of filtered GO terms
  embedding_dim: 256                        # Learnable embedding dimension
  feature_key: "indices"                    # Reads integer indices from featurizer

go_featuriser:
  _target_: profuse.features.go_featurizer.OneHotGOFeaturizer
  term2id: null              # Injected at runtime from dataset manager

fusion:
  _target_: profuse.models.fusion.latent_fusion.LatentFusion
  latent_dim: 512
  hidden_dims: [768]
  dropout: 0.2
  protein_dim: 320           # ESM-2-8M output dim
  label_dim: 256             # GO embedding dim

head:
  _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
  input_dim: ${dataset.num_classes}
  output_dim: ${dataset.num_classes}
  hidden_dims: [512]
  dropout: 0.1
```

**Key architectural choices**:
- **Frozen ESM-2-8M**: Protein sequences encoded with the smallest ESM-2 checkpoint (fast, low memory).
- **SimpleGOEncoder**: Each GO term gets its own learnable 256-dim vector. No inter-term interaction.
- **LatentFusion**: Projects protein (320-dim) and GO (256-dim) into a shared 512-dim latent space, then element-wise multiplies and passes through an MLP for cross-modal interaction.

## Example 4: PO2GO with Transformer GO Encoder (s50)

The **Transformer variant** replaces `SimpleGOEncoder` with `TransformerGOEncoder`, allowing GO terms to **attend to each other** via self-attention. This captures inter-term relationships (e.g., co-occurring terms, parent-child dependencies).

### Complete Script Walkthrough

```bash
#!/bin/bash
set -euo pipefail
cd ~/profuse

pip install -e ".[training]"

export PROFUSE_DATA_DIR=~/profuse/profuse_data/
export TMPDIR=/tmp/profuse_tmp_$$
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

echo "Training PO2GO Transformer (s50) - MFO"

python profuse/train.py \
    model=po2go_transformer \
    dataset=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    exp_name=po2go_transformer_cafa3_bce_s50_mfo \
    trainer.max_epochs=20 \
    dataset.batch_size=128 \
    +dataset.support_threshold=50 \
    output_dir=predictions/cafa3/po2go_transformer_s50 \
    logger.offline=True

profuse benchmark run cafa3 \
    predictions/cafa3/po2go_transformer_s50/predictions_MFO_po2go_transformer_cafa3_bce_s50_mfo.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/po2go_transformer_s50/mfo/
```

### PO2GO Transformer Config Deep Dive

The only difference from `po2go_onehot` is the `go_encoder` section:

```yaml
# profuse/conf/model/po2go_transformer.yaml (go_encoder section)
go_encoder:
  _target_: profuse.models.encoders.go.transformer_go.TransformerGOEncoder
  num_embeddings: ${dataset.num_classes}
  embedding_dim: 256          # Token embedding dimension (= d_model)
  num_heads: 4                # Multi-head self-attention
  num_layers: 2               # Stacked transformer encoder layers
  dim_feedforward: 512        # FFN inner dimension
  dropout: 0.1
  activation: "relu"
  pre_norm: false             # Post-LayerNorm (PyTorch default)
  output_dim: null            # Defaults to embedding_dim (256)
  feature_key: "indices"      # Same input format as SimpleGOEncoder
  freeze_embedding: false
```

**Transformer GO encoder details**:
- **Self-attention**: Each GO term attends to all other candidate terms. Captures co-occurrence patterns and DAG relationships.
- **Sinusoidal positional encoding**: Added to distinguish term ordering (generalises to unseen sequence lengths).
- **Same input/output interface**: Drop-in replacement for `SimpleGOEncoder` — reads `features["indices"]`, outputs `BatchGOEmbeddingOutput`.
- **Higher computational cost**: O(N²) self-attention where N is the number of GO terms. Mitigated by label-space pruning (support threshold).

### When to Choose Which Variant

| Aspect | PO2GO OneHot | PO2GO Transformer |
|--------|-------------|-------------------|
| **GO encoding** | Independent embeddings | Contextualised (self-attention) |
| **Training speed** | Faster | ~20-30% slower per epoch |
| **Memory** | Lower | Higher (attention matrices) |
| **Best for** | Quick experiments, baselines | Capturing GO-term interactions |
| **Label space** | Any size | Benefits from pruning (s50+) |

## Advanced Topics


### Hyperparameter Tuning

ProFuSE supports hyperparameter tuning through Hydra's multirun feature. A basic sweep configuration exists in `profuse/conf/sweep/train_sweep.yaml`.

**Key tunable parameters:**

```text
# Optimizer parameters
optimizer.lr: 0.0001,0.001,0.01
optimizer.weight_decay: 0.0,0.0001,0.001

# Training parameters  
dataset.batch_size: 64,128,256
trainer.max_epochs: 10,20,30

# Model architecture (prediction head)
heads.0.hidden_dims: "[]","[512]","[1024]","[512,256]"

# CNN encoder
protein_encoder.nb_filters: 256,512,1024
```

**Run a sweep:**

```bash
# Using Hydra multirun
python profuse/train.py \
    --multirun \
    model=deepgoplus \
    dataset=cafa3 \
    +dataset.support_threshold=50 \
    dataset.aspect=MFO \
    optimizer.lr=0.0001,0.001,0.01 \
    dataset.batch_size=64,128,256
```

This will run all combinations of the specified parameters.

**For more advanced sweep strategies** (Bayesian optimization, grid search), consider:
- Integrating with Weights & Biases sweeps
- Using Optuna with Hydra
- Ray Tune integration

### Distributed Training

Train on multiple GPUs:

```bash
python profuse/train.py \
    model=deepgoplus \
    dataset=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    +dataset.support_threshold=50 \
    exp_name=deepgoplus_onehot_cafa3_bce_s50_mfo_multigpu \
    trainer.max_epochs=20 \
    dataset.batch_size=512 \
    trainer.devices=4 \
    +trainer.strategy=ddp \
    output_dir=predictions/cafa3/deepgoplus_s50_multigpu \
    logger.offline=True
```

**Benefits**:
- Faster training (scales with number of GPUs)
- Can use larger batches
- Better gradient estimates

**Note**: The `strategy` parameter can be added via command-line override. Common strategies:
- `ddp`: DistributedDataParallel (recommended for multi-GPU)
- `ddp_spawn`: DDP with spawn (more compatible but slower)
- `fsdp`: Fully Sharded Data Parallel (for very large models)

## Troubleshooting

### Common Issues

**1. CUDA out of memory**
```
RuntimeError: CUDA out of memory
```
**Solutions**:
- Reduce `dataset.batch_size`
- Use smaller embedding model
- Enable gradient checkpointing
- Train on CPU (slow)

**2. Poor validation performance**
```
val/fmax stuck at ~0.1-0.2
```
**Solutions**:
- Check data loading (support_threshold consistency)
- Verify embeddings are correct
- Try lower learning rate
- Increase training epochs
- Check for label imbalance

**3. Training divergence (NaN loss)**
```
Training loss: nan
```
**Solutions**:
- Lower learning rate
- Use gradient clipping
- Check for data issues (inf/nan values)
- Reduce batch size

**4. Slow training**
```
Each epoch taking > 1 hour
```
**Solutions**:
- Use precomputed embeddings
- Increase `num_workers` for data loading
- Use GPU acceleration
- Reduce embedding dimension
- Use mixed precision training

**5. Checkpoint loading fails**
```
KeyError: 'model.linear.weight'
```
**Solutions**:
- Ensure support_threshold matches training
- Check model architecture matches checkpoint
- Verify embedding_name is consistent

## Summary

This tutorial covered:
- Neural model architectures (DeepGOPlus, PO2GO with SimpleGOEncoder and TransformerGOEncoder)
- GO encoder-based multi-modal fusion for incorporating ontology structure into predictions
- Support threshold mechanism for label space pruning
- Complete training pipeline from data loading to evaluation
- Configuration options and their impact
- Advanced topics (distributed training, hyperparameter tuning)
- Troubleshooting common issues

**Key takeaways**:
1. Support threshold significantly improves performance and efficiency
2. s50 is recommended for most experiments
3. PO2GO adds GO-term awareness via multi-modal fusion — choose `po2go_onehot` for speed or `po2go_transformer` for contextualised GO representations
4. Use precomputed embeddings for faster training
5. Monitor validation metrics to prevent overfitting
6. Checkpoint best models based on val/fmax

**Next steps**:
- Experiment with different support thresholds
- Compare DeepGOPlus vs PO2GO OneHot vs PO2GO Transformer on your dataset
- Try hyperparameter tuning with sweeps
- Combine neural predictions with baselines in ensembles (see Ensemble Tutorial)
- Train on custom datasets

