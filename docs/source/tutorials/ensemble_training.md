# Training Ensemble Models

This tutorial provides a comprehensive guide to creating ensemble models that combine neural networks with alignment-based methods for protein function prediction. Ensembles leverage complementary strengths of different approaches to achieve superior performance.

## Overview

Ensemble models combine predictions from multiple methods:
- **Neural models**: Learn complex patterns, generalize beyond sequence similarity
- **Alignment-based**: Reliable for proteins with close homologs, interpretable
- **Ensemble**: Best of both worlds through intelligent combination

### Why Ensembles?

**Complementary strengths**:
- Neural models excel on remote homologs
- Alignment-based methods excel on close homologs
- Ensembles capture both patterns

**Empirical results**:
- Neural models excel on remote homologs with limited homology
- Alignment-based methods excel on close homologs with strong sequence similarity
- Ensembles typically outperform individual methods by significant margins ✨

## Ensemble Architecture

### High-Level Design

```
┌──────────────────────┐      ┌──────────────────────┐
│  Test Protein        │      │  Test Protein        │
│  "MKVLWAALLV..."     │      │  "MKVLWAALLV..."     │
└──────────┬───────────┘      └──────────┬───────────┘
           │                              │
           ↓                              ↓
┌──────────────────────┐      ┌──────────────────────┐
│  Neural Member       │      │  Alignment Member    │
│  (DeepGOPlus)        │      │  (Diamond/MMseqs2)   │
└──────────┬───────────┘      └──────────┬───────────┘
           │                              │
           │  Predictions                 │  Predictions
           │  GO→Score                    │  GO→Score
           │                              │
           └──────────────┬───────────────┘
                          ↓
                 ┌────────────────────┐
                 │  Ensemble Model    │
                 │  (Weighted Avg)    │
                 └────────┬───────────┘
                          │
                          ↓
                 ┌────────────────────┐
                 │  Final Predictions │
                 │  GO→Score          │
                 └────────────────────┘
```

### Key Concepts

**Ensemble Members**: Individual predictors that contribute to the ensemble
- **Neural members**: Trained models (DeepGOPlus, ESM-based, etc.)
- **Alignment members**: Baseline methods (Diamond, MMseqs2, BLAST)

**Combination Strategy**: How to merge member predictions
- **Weighted sum/average**: Each member has a configurable weight
- **Noisy OR**: Probabilistic OR combination
- **Logit mean**: Weighted mean in logit space

**Label Space Handling**: Ensemble automatically handles different label spaces
- Neural models may predict subset of GO terms (e.g., s50 filtering)
- File prediction members can include full GO space
- Combiner handles missing predictions gracefully

## Ensemble Pipeline Flow

```
┌─────────────────────────────────────────────────────┐
│ Phase 1: Load Member Configurations                │
├─────────────────────────────────────────────────────┤
│ - Load ensemble_members config (member types, weights)│
│ - Load ensemble_combiner config (combination strategy)│
│ - Load dataset config (aspect, label maps)         │
└─────────────────┬───────────────────────────────────┘
                  │
                  ↓
┌─────────────────────────────────────────────────────┐
│ Phase 2: Initialize Ensemble Members               │
├─────────────────────────────────────────────────────┤
│ Neural Member (NeuralEnsembleMember):              │
│  - Load model checkpoint                            │
│  - Load label map from dataset                      │
│  - Set member weight                                │
│                                                     │
│ File Prediction Member (FilePredictionEnsembleMember): │
│  - Load predictions from CSV file                   │
│  - Parse protein_id, go_term, score format          │
│  - Set member weight                                │
└─────────────────┬───────────────────────────────────┘
                  │
                  ↓
┌─────────────────────────────────────────────────────┐
│ Phase 3: Generate Member Predictions               │
├─────────────────────────────────────────────────────┤
│ For each test protein:                             │
│                                                     │
│  Neural Member:                                     │
│   - Run model inference                             │
│   - Generate GO term scores                         │
│                                                     │
│  File Prediction Member:                            │
│   - Look up protein in loaded predictions           │
│   - Return pre-computed GO term scores              │
└─────────────────┬───────────────────────────────────┘
                  │
                  ↓
┌─────────────────────────────────────────────────────┐
│ Phase 4: Combine Predictions                       │
├─────────────────────────────────────────────────────┤
│ Combiner processes member predictions:             │
│                                                     │
│  1. Stack member scores into tensor                 │
│     Shape: [num_members, batch_size, num_labels]   │
│                                                     │
│  2. Apply combination strategy (e.g., weighted sum) │
│     - WeightedSumCombiner: weighted average        │
│     - NoisyORCombiner: probabilistic OR            │
│     - LogitMeanCombiner: mean in logit space       │
│                                                     │
│  3. Return combined scores                          │
│     Shape: [batch_size, num_labels]                │
│     ensemble_score = ensemble_score / Σ weights    │
└─────────────────┬───────────────────────────────────┘
                  │
                  ↓
┌─────────────────────────────────────────────────────┐
│ Phase 5: Save Ensemble Predictions                 │
├─────────────────────────────────────────────────────┤
│ Output format: predictions_{ASPECT}_ensemble.csv    │
│ CSV format: protein_id,go_term,score               │
└─────────────────────────────────────────────────────┘
```

## Example 1: DeepGOPlus + Diamond Ensemble

### Complete Script Walkthrough

```bash
#!/bin/bash

set -euo pipefail

cd ~/profuse

export PROFUSE_DATA_DIR=~/profuse/profuse_data/
export TMPDIR=/tmp/profuse_tmp_$$
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "Ensemble: DeepGOPlus + Diamond - MFO"
echo "========================================"

# Run ensemble inference
python profuse/ensemble.py \
    dataset=cafa3 \
    dataset.aspect=MFO \
    ensemble_config=cafa3_deepgoplus_diamond_mfo \
    output_path=predictions/cafa3/ensemble_diamond/predictions_MFO_ensemble.csv

echo "Ensemble inference complete!"

# Benchmark results
profuse benchmark run cafa3 \
    predictions/cafa3/ensemble_diamond/predictions_MFO_ensemble.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/ensemble_diamond/mfo/
```

### Command Line Parameters

```yaml
dataset=cafa3
dataset.aspect=MFO
```
- Which dataset to run inference on
- Must match the dataset used for training members

```yaml
ensemble_config=cafa3_deepgoplus_diamond_mfo
```
- Loads ensemble member configuration file
- Specifies members and their weights
- Config: `profuse/conf/ensemble_members/cafa3_deepgoplus_diamond_mfo.yaml`
- Also uses combiner config: `profuse/conf/ensemble_combiner/weighted_sum.yaml`

```yaml
output_path=predictions/cafa3/ensemble_diamond/predictions_MFO_ensemble.csv
```
- Where to save combined predictions
- Format: `protein_id,go_term,score`

### Ensemble Configuration File

**`profuse/conf/ensemble_members/cafa3_deepgoplus_diamond_mfo.yaml`**:

```yaml
members:
  # Neural member: DeepGOPlus trained on CAFA3 MFO
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: deepgoplus
    weight: 0.45                   # Neural model contribution
    use_probabilities: true
    id2label: ${dataset.label_map_path}
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_mfo/checkpoints
      filename: best_model.ckpt
      config_override:
        _convert_: all
  
  # Alignment member: Diamond baseline predictions from file
  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: diamond
    filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
    weight: 0.55                   # Alignment method contribution
```

**`profuse/conf/ensemble_combiner/weighted_sum.yaml`**:

```yaml
combiner:
  _target_: profuse.models.ensemble.base.WeightedSumCombiner
  normalize_weights: true          # Normalize weights to sum to 1.0
```

### Configuration Explained

#### Member Types

**Neural Member** (`NeuralEnsembleMember`):
```yaml
- _target_: profuse.models.ensemble.base.NeuralEnsembleMember
  name: deepgoplus
  weight: 0.45
  model:
    _target_: profuse.models.base_model.BaseModel.load_from_dir
    load_dir: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_mfo/checkpoints
    filename: best_model.ckpt
```
- Loads trained neural model from checkpoint directory
- Performs inference on test proteins
- Uses label map from dataset configuration

**File Prediction Member** (`FilePredictionEnsembleMember`):
```yaml
- _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
  name: diamond
  filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
  weight: 0.55
```
- Loads pre-generated predictions from CSV file
- Useful for baseline methods (Diamond, MMseqs2, BLAST)
- Predictions must be in format: `protein_id,go_term,score`

#### Member Weights

```yaml
weight: 0.45  # Neural member
weight: 0.55  # Alignment member
```

**How to set weights**:
1. **Equal weights** (0.5, 0.5): Simple baseline, often works well
2. **Validation-based**: Tune on validation set
   - Higher weight to more accurate member
   - Balance based on member performance
3. **Grid search**: Try multiple combinations (0.5/0.5, 0.6/0.4, 0.4/0.6, etc.)
4. **Learned weights**: Train a meta-learner to learn optimal combination

**Combiner Configuration**:
```yaml
combiner:
  _target_: profuse.models.ensemble.base.WeightedSumCombiner
  normalize_weights: true
```
- If `normalize_weights: true`: Weights are normalized to sum to 1.0
- If `normalize_weights: false`: Weights used as-is (can sum to > 1.0)

#### Combination Methods

The combiner is specified in `profuse/conf/ensemble_combiner/` configuration files.

**Available Combiners**:

**1. WeightedSumCombiner** (most common):
```yaml
combiner:
  _target_: profuse.models.ensemble.base.WeightedSumCombiner
  normalize_weights: true
```
- Computes weighted sum/average of member predictions
- With `normalize_weights: true`: behaves like weighted mean
- With `normalize_weights: false`: behaves like weighted sum

**2. NoisyORCombiner**:
```yaml
combiner:
  _target_: profuse.models.ensemble.base.NoisyORCombiner
  normalize_weights: false
```
- Probabilistic OR combination: `p_comb = 1 - ∏(1 - p_m)^w_m`
- Useful when any positive signal is meaningful

**3. LogitMeanCombiner**:
```yaml
combiner:
  _target_: profuse.models.ensemble.base.LogitMeanCombiner
  normalize_weights: true
```
- Weighted mean in logit space (respects strong opinions)
- Better for combining probability predictions

**4. MetaLearnerCombiner**:
```yaml
combiner:
  _target_: profuse.models.ensemble.base.MetaLearnerCombiner
  meta_model_path: path/to/trained_meta_model.pkl
```
- Uses trained meta-model (e.g., Random Forest) to combine predictions
- Requires separate meta-training step

### Understanding Ensemble Execution

#### Step 1: Member Initialization

```python
# In ensemble.py (simplified view)

# Members are instantiated via Hydra from config
# Each member is a subclass of EnsembleMember

# Neural member instantiation:
neural_member = NeuralEnsembleMember(
    name="deepgoplus",
    weight=0.45,
    use_probabilities=True,
    id2label=label_map_path,
    model=BaseModel.load_from_dir(
        load_dir="models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_mfo/checkpoints",
        filename="best_model.ckpt"
    )
)

# File prediction member instantiation:
file_member = FilePredictionEnsembleMember(
    name="diamond",
    weight=0.55,
    filepath="predictions/cafa3/diamond/predictions_MFO_diamond.csv"
)

# Combiner instantiation:
combiner = WeightedSumCombiner(
    normalize_weights=True
)

# Create ensemble model
ensemble = EnsembleModel(
    members=[neural_member, file_member],
    combiner=combiner
)
```

#### Step 2: Generate Member Predictions

```python
# For each ensemble member, generate predictions
member_predictions = {}

for member in ensemble.members:
    print(f"Generating predictions for member: {member.name}")
    
    if isinstance(member, NeuralEnsembleMember):
        # Neural member performs inference on test data
        # The member internally handles model loading and prediction
        predictions = member.predict(test_data)
        # Returns: Dict[protein_id, Dict[go_term, score]]
        
        member_predictions[member.name] = predictions
    
    elif isinstance(member, FilePredictionEnsembleMember):
        # File member reads predictions from CSV
        predictions = member.predict()
        # Loads from: protein_id,go_term,score CSV format
        # Returns: Dict[protein_id, Dict[go_term, score]]
        
        member_predictions[member.name] = predictions
```

#### Step 3: Combine Predictions

```python
# Combine predictions from all members using the combiner
# The combiner handles weight normalization and score aggregation

# Collect member predictions as tensors
# Shape: [num_members, batch_size, num_labels]
member_score_tensors = []
for member in ensemble.members:
    scores = member_predictions[member.name]
    # Convert to tensor format expected by combiner
    member_score_tensors.append(scores)

stacked_scores = torch.stack(member_score_tensors, dim=0)

# Get member weights
weights = torch.tensor([m.weight for m in ensemble.members])

# Combine using the combiner
ensemble_scores = ensemble.combiner.combine(
    stacked=stacked_scores,
    weights=weights
)
# Returns: [batch_size, num_labels] tensor

# Convert back to dictionary format for saving
ensemble_predictions = convert_to_dict(ensemble_scores, protein_ids, go_terms)
```

#### Step 4: Save Predictions

```python
# Convert to CSV format
with open(output_path, 'w') as f:
    f.write("protein_id,go_term,score\n")
    
    for protein_id, go_scores in ensemble_predictions:
        for go_term, score in go_scores.items():
            f.write(f"{protein_id},{go_term},{score:.6f}\n")
```

## Example 2: DeepGOPlus (s50) + Diamond Ensemble

Now let's handle the case where the neural model was trained with support threshold filtering:

### Script Example

```bash
#!/bin/bash

set -euo pipefail

cd ~/profuse

export PROFUSE_DATA_DIR=~/profuse/profuse_data/

echo "========================================"
echo "Ensemble: DeepGOPlus (s50) + Diamond - MFO"
echo "========================================"

python profuse/ensemble.py \
    dataset=cafa3 \
    +dataset.support_threshold=50 \
    dataset.aspect=MFO \
    ensemble_config=cafa3_deepgoplus_s50_diamond_mfo \
    output_path=predictions/cafa3/ensemble_diamond_s50/predictions_MFO_ensemble_s50.csv

profuse benchmark run cafa3 \
    predictions/cafa3/ensemble_diamond_s50/predictions_MFO_ensemble_s50.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/ensemble_diamond_s50/mfo/
```

### Key Difference: Support Threshold Parameter

```yaml
+dataset.support_threshold=50
```

**Why this is needed**:
- Neural model was trained with `support_threshold=50`
- Model outputs only 633 GO terms
- Ensemble needs to know this to properly setup the dataset
- Auto-detection will filter label map from 6393 → 633 terms

### Ensemble Configuration for s50

**`profuse/conf/ensemble_members/cafa3_deepgoplus_s50_diamond_mfo.yaml`**:

```yaml
members:
  # Neural member: DeepGOPlus trained with support_threshold=50
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: deepgoplus_s50
    weight: 0.45
    use_probabilities: true
    id2label: ${dataset.label_map_path}
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50_mfo/checkpoints
      filename: best_model.ckpt
      config_override:
        _convert_: all
  
  # Alignment member: Diamond baseline predictions
  - _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
    name: diamond
    filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
    weight: 0.55
```

**Note**: When the neural model was trained with `support_threshold=50`, ensure the dataset config in `ensemble.yaml` includes `+dataset.support_threshold=50` so label maps are properly loaded.

### Critical Configuration Points

**1. Dataset configuration includes support_threshold**:
When running ensemble with s50 model:
```bash
python profuse/ensemble.py \
    dataset=cafa3 \
    +dataset.support_threshold=50 \
    ...
```
- Ensures label map is properly loaded for filtered model
- Neural model output dimension matches filtered label space

**2. File prediction member uses full label space**:
```yaml
- _target_: profuse.models.ensemble.base.FilePredictionEnsembleMember
  filepath: predictions/cafa3/diamond/predictions_MFO_diamond.csv
```
- Diamond predictions include all GO terms
- Can predict any GO term in the ontology

**3. Ensemble automatically handles different label spaces**:
```python
# Neural member predicts: 633 GO terms
neural_predictions = {
    'GO:0003677': 0.92,
    'GO:0003824': 0.85,
    # ... only frequent terms
}

# Baseline predicts: 6393 GO terms (including rare ones)
baseline_predictions = {
    'GO:0003677': 0.88,
    'GO:0003824': 0.79,
    'GO:0000001': 0.12,  # Rare term not in neural predictions
    # ... all terms
}

# Ensemble combines:
ensemble_predictions = {
    'GO:0003677': 0.65 * 0.92 + 0.35 * 0.88 = 0.906,  # Both contribute
    'GO:0003824': 0.65 * 0.85 + 0.35 * 0.79 = 0.829,  # Both contribute
    'GO:0000001': 0.65 * 0.00 + 0.35 * 0.12 = 0.042,  # Only baseline
    # ...
}
```

### Label Space Handling

The ensemble system automatically handles members with different label spaces:

**Neural member** (trained with support_threshold=50):
- Outputs scores for filtered GO terms only
- Example: Predicts for GO terms with ≥50 training examples

**File prediction member** (e.g., Diamond):
- Can predict any GO term in the ontology
- Includes both frequent and rare GO terms

**Ensemble combination**:
- For GO terms predicted by both: weighted combination of both scores
- For GO terms predicted only by file member: uses that member's score
- The combiner handles missing predictions gracefully (treats as zero contribution)

**Best practice**: Ensure the dataset configuration matches the model's training configuration:
```bash
# If neural model was trained with support_threshold=50
python profuse/ensemble.py \
    dataset=cafa3 \
    +dataset.support_threshold=50 \
    dataset.aspect=MFO \
    ensemble_config=cafa3_deepgoplus_s50_diamond_mfo
```

## Multi-Aspect Ensemble

Run ensemble for all three GO aspects:

```bash
#!/bin/bash

set -euo pipefail

ASPECTS=("MFO" "BPO" "CCO")
SUPPORT_THRESHOLD=50

for ASPECT in "${ASPECTS[@]}"; do
    echo "========================================"
    echo "Ensemble: DeepGOPlus s50 + Diamond - $ASPECT"
    echo "========================================"
    
    python profuse/ensemble.py \
        dataset=cafa3 \
        +dataset.support_threshold=$SUPPORT_THRESHOLD \
        dataset.aspect=$ASPECT \
        ensemble_config=cafa3_deepgoplus_s${SUPPORT_THRESHOLD}_diamond_${ASPECT,,} \
        output_path=predictions/cafa3/ensemble_diamond_s${SUPPORT_THRESHOLD}/predictions_${ASPECT}_ensemble_s${SUPPORT_THRESHOLD}.csv
    
    profuse benchmark run cafa3 \
        predictions/cafa3/ensemble_diamond_s${SUPPORT_THRESHOLD}/predictions_${ASPECT}_ensemble_s${SUPPORT_THRESHOLD}.csv \
        --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
        --save-dir results/cafa3/ensemble_diamond_s${SUPPORT_THRESHOLD}/${ASPECT,,}/
done
```

## Advanced Ensemble Techniques

### 1. Multi-Member Ensembles

Combine more than two members:

```yaml
members:
  # Neural member 1: DeepGOPlus
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: deepgoplus_s50
    weight: 0.40
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/deepgoplus_s50/checkpoints
      filename: best_model.ckpt
  
  # Neural member 2: ESM-based model
  - _target_: profuse.models.ensemble.base.NeuralEnsembleMember
    name: esm_classifier_s50
    weight: 0.35
    model:
      _target_: profuse.models.base_model.BaseModel.load_from_dir
      load_dir: models/cafa3/MFO/esm_classifier_s50/checkpoints
      filename: best_model.ckpt
  
  # Alignment member 1: Diamond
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

### 2. Learned Ensemble Weights

Train a meta-model to learn optimal weights:

```python
# In ensemble_train.py

# 1. Generate validation predictions from each member
val_predictions = {}
for member in ensemble.members:
    val_predictions[member.name] = member.predict(val_set)

# 2. Define weight parameters
weights = nn.Parameter(torch.ones(len(members)) / len(members))

# 3. Optimize weights to maximize validation Fmax
optimizer = torch.optim.Adam([weights], lr=0.01)

for epoch in range(100):
    # Combine predictions with current weights
    ensemble_preds = combine_with_weights(val_predictions, weights)
    
    # Compute validation metric
    fmax = compute_fmax(ensemble_preds, val_labels)
    
    # Optimize (minimize negative Fmax)
    loss = -fmax
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Project weights to [0, 1] and normalize
    weights.data = F.softmax(weights.data, dim=0)

# 4. Use learned weights in ensemble config
final_weights = weights.detach().cpu().numpy()
print(f"Learned weights: {final_weights}")
```

### 3. Conditional Ensembles

Use different weights based on protein characteristics:

```python
# Adaptive weighting based on alignment E-value
def adaptive_ensemble(neural_pred, baseline_pred, e_value):
    if e_value < 1e-10:  # Very close homolog found
        # Trust alignment more
        weight_neural = 0.3
        weight_baseline = 0.7
    elif e_value < 1e-3:  # Moderate homolog
        # Balanced
        weight_neural = 0.5
        weight_baseline = 0.5
    else:  # No close homolog (remote or orphan protein)
        # Trust neural more
        weight_neural = 0.8
        weight_baseline = 0.2
    
    ensemble_score = (
        weight_neural * neural_pred +
        weight_baseline * baseline_pred
    )
    return ensemble_score
```

### 4. Stacked Ensembles

Use member predictions as features for a second-level model:

```python
# Level 1: Base models
deepgoplus_pred = model1.predict(protein)     # [num_go_terms]
diamond_pred = model2.predict(protein)        # [num_go_terms]
mmseqs2_pred = model3.predict(protein)        # [num_go_terms]

# Stack predictions as features
features = torch.cat([
    deepgoplus_pred,
    diamond_pred,
    mmseqs2_pred
], dim=-1)  # [3 * num_go_terms]

# Level 2: Meta-model
meta_model = MLP(input_dim=3*num_go_terms, output_dim=num_go_terms)
final_pred = meta_model(features)             # [num_go_terms]
```

## Troubleshooting

### Common Issues

**1. Label map mismatch**
```
Warning: Label space mismatch detected
```
**Solutions**:
- Add `+dataset.support_threshold=50` to ensemble command if model was trained with filtering
- Ensure dataset configuration matches model training configuration
- Check that label_map_path points to correct file

**2. Model checkpoint not found**
```
FileNotFoundError: Checkpoint not found
```
**Solutions**:
- Verify `load_dir` path is correct in ensemble member config
- Ensure neural model was trained before running ensemble
- Check that `filename` (e.g., `best_model.ckpt`) exists in the checkpoint directory

**3. Poor ensemble performance (worse than individual members)**
**Solutions**:
- Check if members are making diverse predictions (not just copying each other)
- Try different weight combinations
- Verify members were trained on same dataset split
- Check for preprocessing inconsistencies
- Ensure members use compatible prediction formats

**4. Slow ensemble inference**
**Solutions**:
- Use FilePredictionEnsembleMember for baselines (loads from CSV) instead of computing on-the-fly
- Increase batch size in dataset configuration
- Ensure predictions are pre-generated for all baseline members
- Use GPU acceleration for neural members if available

**5. Prediction format errors**
```
Error: Cannot parse prediction file
```
**Solutions**:
- Verify CSV format is correct: `protein_id,go_term,score`
- Check for missing headers in prediction files
- Ensure GO term IDs are in correct format (e.g., GO:0003677)
- Validate that file paths in FilePredictionEnsembleMember are correct

## Performance Characteristics

Ensemble models typically demonstrate significant improvements over individual methods:

**Observed patterns**:
- Neural models with support threshold filtering generally outperform vanilla versions
- Alignment-based methods provide complementary predictions, especially for proteins with close homologs
- **Ensemble combinations** consistently outperform individual members ✨
- Multi-member ensembles (3+ members) can provide additional gains over two-member ensembles

**Relative improvements**:
- Ensembles typically show substantial gains over the best single method
- Improvements are most pronounced when members make diverse predictions
- Benefits are consistent across all three GO aspects (MFO, BPO, CCO)

## Best Practices

### 1. Member Selection

**Choose diverse members**:
- Neural + Alignment (complementary strategies)
- Different neural architectures (DeepGOPlus + ESM-classifier)
- Different alignment tools (Diamond + MMseqs2)

**Quality over quantity**:
- 2-3 strong members > 5 weak members
- Each member should contribute unique information

### 2. Weight Tuning

**Start simple**:
```yaml
# First try: Equal weights
weight: 0.5  # For both members
```

**Tune on validation set**:
```python
# Grid search
weights = [(0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (0.4, 0.6)]
best_fmax = 0
best_weights = None

for w_neural, w_baseline in weights:
    fmax = evaluate_ensemble(val_set, weights=(w_neural, w_baseline))
    if fmax > best_fmax:
        best_fmax = fmax
        best_weights = (w_neural, w_baseline)
```

**Consider learned weights** for final models.

### 3. Consistency Checks

**Verify member compatibility**:
- Same dataset version
- Same GO ontology version
- Same test set
- Consistent preprocessing

**Test members individually** before ensembling:
```bash
# Test neural member
python profuse/inference.py checkpoint_path=models/.../best.ckpt ...

# Test baseline member
python profuse/baseline.py mode=inference ...

# Verify both produce predictions on same test set
# Then combine in ensemble
```

### 4. Reproducibility

**Document everything**:
```yaml
# ensemble_config.yaml (add as comments for tracking)
members:
  - name: deepgoplus_s50_cafa3_mfo_v1
    # Training info:
    # - checkpoint: models/cafa3/MFO/deepgoplus_s50/checkpoints/best_model.ckpt
    # - training_date: 2024-01-15
    # - training_command: python profuse/train.py model=deepgoplus +dataset.support_threshold=50
    # - validation performance: strong on filtered label space
    
  - name: diamond_cafa3_mfo_v1
    # Database info:
    # - database_date: 2024-01-15
    # - predictions generated: 2024-01-16
    # - validation performance: strong on close homologs
```

## Summary

This tutorial covered:
- Ensemble architecture combining neural and alignment methods
- Auto-detection mechanism for handling different label spaces
- Complete pipeline from member initialization to final predictions
- Support threshold handling in ensembles (s50 models)
- Advanced techniques (multi-member, learned weights, stacking)
- Troubleshooting common issues

**Key takeaways**:
1. Ensembles combine complementary strengths of different methods
2. Use NeuralEnsembleMember for trained models and FilePredictionEnsembleMember for pre-generated predictions
3. WeightedSumCombiner is the most common combination strategy
4. Ensure dataset configuration matches model training (especially support_threshold)
5. Weight tuning on validation set can improve performance
6. Ensembles typically show substantial improvements over individual methods

**Next steps**:
- Experiment with different member combinations
- Tune ensemble weights on validation set
- Try multi-member ensembles (3+ members)
- Explore learned weights and stacking
- Apply to custom datasets and domains
