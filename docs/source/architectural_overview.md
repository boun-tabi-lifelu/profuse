# Architectural Overview

profuse has three main modules: data (`profuse/data/`), models (`profuse/models/`) and evaluation
(`profuse/evaluation/`). Hydra configs and a command-line interface drive them.

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                     profuse                                      │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────────────┐  │
│  │   Data Module  │  │  Models Module │  │         Evaluation Module          │  │
│  │                │  │                │  │                                    │  │
│  │ • Downloaders  │─▶│ • Encoders     │─▶│ • Evaluator (CAFA-style)           │  │
│  │ • Datasets     │  │ • Pooling      │  │ • Metrics Calculator               │  │
│  │ • Splitting    │  │ • Fusion       │  │ • GO Ontology Handler              │  │
│  │ • Benchmarks*  │  │ • Pred. Heads  │  │ • Validation & Schemas             │  │
│  │ • I/O Utils    │  │ • Lightning    │  │ • Statistical Analysis             │  │
│  └────────────────┘  │ • Baselines**  │  └────────────────────────────────────┘  │
│                      └────────────────┘                       ▲                  │
│                               │                               │                  │
│                               ▼                               │                  │
│                      ┌────────────────┐                       │                  │
│                      │ Benchmarking   │───────────────────────┘                  │
│                      │ • Train Models │                                          │
│                      │ • Generate     │                                          │
│                      │   Predictions  │                                          │
│                      │ • Compare      │                                          │
│                      │   Performance  │                                          │
│                      └────────────────┘                                          │
│                                                                                  │
│  * Benchmarks = Registered datasets with standardized evaluation protocols       │
│  ** Baselines = Alignment-based reference methods (BLAST, DIAMOND, MMseqs2)      │
├──────────────────────────────────────────────────────────────────────────────────┤
│                          Configuration & CLI Interface                           │
└──────────────────────────────────────────────────────────────────────────────────┘
```

## Data Module Architecture

The data module (`profuse/data/`) takes data from the raw sources to the datasets that models read.

### Data Sources

```python
# Supported data sources
data_sources = {
    "UniProt": "Protein sequences and functional annotations",
    "PDB": "Experimental protein structures", 
    "AlphaFold DB": "Predicted protein structures",
    "Gene Ontology": "Hierarchical functional classifications",
    "CAFA": "Benchmark evaluation datasets",
    "Benchmarks": "Registered datasets with standardized evaluation protocols",
    "Custom": "User-provided datasets"
}
```

### Dataset Management (ProteinDatasetManager)

The `ProteinDatasetManager` handles:

- **Download**: retrieval from multiple sources
- **Loading**: Format-specific parsers (CAFA5, PDBch, JSON)
- **Filtering**: GO evidence codes, quality metrics, completeness
- **Validation**: Data integrity and format compliance
- **Caching**: storage and retrieval of processed datasets

### Dataset Splitting Strategies

```python
splitting_strategies = {
    "random": "Random partitioning",
    "temporal": "Time-based splits using release dates",
    "species": "Organism-based splits for cross-species evaluation", 
    "sequence_similarity": "MMseqs sequence-similarity splits by default (CD-HIT also supported)",
    "structural_similarity": "Foldseek clustering by structural similarity"
}
```

### Data Schema

The record types are dataclasses in `profuse/data/dataset.py`:

```python
@dataclass
class StructureInfo:
    """Structure information for a protein."""
    source: StructureSource  # "pdb" or "afdb"
    structure_id: str  # e.g., "1AKE_A" or "AF-P00533-F1"
    chain: Optional[str] = None
    resolution: Optional[float] = None
    coverage: Optional[float] = None
    method: Optional[str] = None
    length: Optional[int] = None
    path: Optional[str] = None
    file_key: Optional[str] = None
    metadata: Dict[str, Union[str, float]] = field(default_factory=dict)

@dataclass
class GOAnnotation:
    """GO annotation for a protein."""
    term_id: str
    aspect: Optional[OntologyAspect] = None  # "MFO", "BPO", or "CCO"
    evidence_code: Optional[Union[str, List[str]]] = None

@dataclass
class ProteinRecord:
    """Protein record containing sequence, GO annotations, and structure information."""
    uid: str  # UniProt ID
    sequence: Optional[str] = None
    labels: Optional[List[int]] = None  # Numeric label indices for ML
    go_annotations: List[GOAnnotation] = field(default_factory=list)
    structures: Dict[str, StructureInfo] = field(default_factory=dict)
    preferred_structure_id: Optional[str] = None
    taxon_id: Optional[str] = None
    taxon_name: Optional[str] = None
    metadata: Dict[str, Union[str, float, int]] = field(default_factory=dict)
    
@dataclass 
class ProteinDataset:
    """Protein dataset containing protein records."""
    records: Dict[str, ProteinRecord] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
```

## Models Module Architecture

The models module (`profuse/models/`) contains:

1. **Components** from which models are assembled: encoders, pooling, fusion and prediction heads
2. **Reference implementations**: baseline models for benchmark comparisons

### Core Model Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Protein Encoder │    │    Pooling      │    │ Prediction Head │
│                 │    │                 │    │                 │
│ • ESM-2         │───▶│ • Mean          │───▶│ • Classifier    │
│ • InterPLM      │    │ • Max           │    │ • Multi-label   │
│ • Structure     │    │ • Attention     │    │ • Hierarchical  │
│ • Custom        │    │ • Custom        │    │ • Custom        │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        │                                               ▲
        │                                               │
        │  ┌──────────────┐   ┌─────────────────┐       │
        │  │ GO Featurizer│──▶│   GO Encoder     │       │
        │  │              │   │                  │       │
        │  │ • OneHot     │   │ • Simple (embed) │       │
        │  │   Featurizer │   │ • Transformer    │       │
        │  └──────────────┘   │ • SBert (text)   │       │
        │                     │ • Pretrained     │       │
        │                     └────────┬─────────┘       │
        │                              │                 │
        │                     ┌────────▼─────────┐       │
        └────────────────────▶│  Fusion Module   │───────┘
                              │                  │
                              │ • LatentFusion   │
                              │ • Cross-Attn     │
                              │ • AdaAF          │
                              │ • Custom         │
                              └──────────────────┘
```

### BaseModel Architecture

The forward pass of `BaseModel`:

```python
class BaseModel(nn.Module):
    def __init__(self,
                 protein_encoder: BaseProteinEncoder,
                 pooling: BasePooling,
                 heads: List[BasePredictionHead],
                 go_encoder: Optional[BaseGOEncoder] = None,
                 fusion: Optional[Dict[str, BaseFusion]] = None):
        # Component initialization
    
    def forward(self, protein_input, go_input=None):
        # 1. Encode protein
        protein_repr = self.protein_encoder(protein_input)
        
        # 2. Early fusion (if configured)
        if "early" in self.fusions:
            protein_repr = self.fusions["early"](protein_repr)
        
        # 3. Pooling (residue → protein level)
        if isinstance(protein_repr, BatchResidueEmbeddingOutput):
            protein_repr = self.pooling(protein_repr)
        
        # 4. Cross-modal fusion (if GO input provided)
        if go_input is not None:
            go_repr = self.go_encoder(go_input)
            protein_repr = self.fusions["crossmodal"](protein_repr, go_repr)
        
        # 5. Late fusion (if configured)
        if "late" in self.fusions:
            protein_repr = self.fusions["late"](protein_repr)
        
        # 6. Prediction heads
        predictions = [head(protein_repr) for head in self.heads]
        
        return BatchAnnotationOutput(...)
```

### Encoder Architecture

**Protein Encoders** map protein inputs to embeddings:

```python
class BaseProteinEncoder(nn.Module):
    @abstractmethod
    def forward(self, protein_input: BatchProteinInput) -> BatchEmbeddingOutput:
        pass

# Available encoders:
encoders = {
    "ESMProteinEncoder": "ESM-1b, ESM-1v and ESM-2 (8M to 15B) protein language models",
    "InterPLMEncoder": "InterPLM protein language model", 
    "GNNEncoder": "Graph neural network over protein structure graphs (profuse/models/encoders/structure/)",
    "MultiModalEncoder": "Base class for encoders that combine several modalities"
}
```

**GO Featurizers** convert raw GO term lists into model-ready tensor features:

```python
# Located in profuse/features/go_featurizer.py
go_featurizers = {
    "OneHotGOFeaturizer": "Maps GO terms → integer indices via term2id mapping",
}
# A featurizer populates go_input.features["indices"] with a LongTensor
# of GO term indices, consumed downstream by any index-based GO encoder.
```

**GO Encoders** transform featurized GO terms into learned representations for multi-modal fusion:

```python
class BaseGOEncoder(nn.Module):
    @abstractmethod  
    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        pass

# Available GO encoders (profuse/models/encoders/go/; PrecomputedGOEncoder in profuse/models/encoders/base.py)
go_encoders = {
    "SimpleGOEncoder":       "Learnable embedding lookup (nn.Embedding)",
    "TransformerGOEncoder":  "Embedding + TransformerEncoder — GO terms attend to each other",
    "SBertGOEncoder":        "Sentence-BERT encoding of GO term descriptions",
    "PretrainedGOEncoder":   "Pre-computed embeddings (e.g., Node2Vec)",
    "PrecomputedGOEncoder":  "Wraps pre-loaded embedding tensors",
}
```

### Reusable Architectures

Modality-agnostic building blocks in `profuse/models/architectures/`:

```python
architectures = {
    "MLPArchitecture":                  "Multi-layer perceptron (hidden dims, dropout, activation)",
    "MultiKernelCNN":                   "Multi-kernel 1D CNN for protein sequences",
    "TransformerEncoderArchitecture":    "Self-attention stack (sinusoidal PE, pre-norm option)",
    "TransformerDecoderArchitecture":    "Cross-attention stack (memory projection, masks)",
}
```

These architectures are wrapped by domain-specific encoders. For example, `TransformerGOEncoder` composes `nn.Embedding` + `TransformerEncoderArchitecture` internally.

### ProteinGOFusion Pipeline

ProteinGOFusion is a multi-modal model that fuses protein (ESM) and GO (learned embedding) representations:

```
Protein branch:  Sequence → ESM-2 → MeanPooling → protein embedding
                                                           │
                                                     ┌─────▼─────┐
                                                     │  Latent    │
GO branch:       GO terms → Featurizer → GOEncoder → │  Fusion    │ → Head → Predictions
                  (OneHotGOFeaturizer)   (Simple or   │ (MLP + BN) │
                                         Transformer) └───────────┘
```

Available ProteinGOFusion variants (`experiments/configs/model/`):
- `protein_go_fusion_onehot`: SimpleGOEncoder (embedding lookup)
- `protein_go_fusion_transformer`: TransformerGOEncoder (self-attention over GO terms)

### Pooling Strategies

Pooling modules aggregate residue-level representations to protein-level:

```python
pooling_methods = {
    "MeanPooling": "Mean aggregation",
    "MaxPooling": "Maximum value aggregation", 
    "SumPooling": "Sum aggregation",
    "MultiHeadAttentionPooling": "Residue MLP and multi-head softmax attention weights (profuse/models/pooling/attention.py)",
}
```

### Fusion Mechanisms

Fusion modules combine information from different modalities:

```python
fusion_types = {
    "early": "Pre-pooling feature fusion",
    "late": "Post-pooling feature fusion", 
    "crossmodal": "Fusion of protein and GO representations (e.g. LatentFusion, CrossAttnFusion)",
    "AdaAFFusion": "Adaptive augmentation fusion (adaAF) of same-shape embeddings",
    "custom": "User-defined fusion strategies (BaseFusion subclasses)"
}
```

### Prediction Heads

Prediction heads map protein representations to functional annotations:

```python
class FunctionPredictionHead(BasePredictionHead):
    def __init__(self, input_dim: int, output_dim: int, 
                 hidden_dims: List[int], dropout: float = 0.1):
        # MLP architecture for multi-label classification
        
    def forward(self, embeddings: BatchEmbeddingOutput) -> BatchAnnotationOutput:
        # Prediction logic
```

### Alignment-Based Baselines

Alignment-based reference methods are in `profuse/models/baselines/`.

```python
# Alignment-based baseline implementations
baseline_methods = {
    "BlastBaseline": "BLAST-based k-NN function transfer",
    "DiamondBaseline": "DIAMOND-based k-NN function transfer",
    "MMSeqs2Baseline": "MMseqs2-based k-NN function transfer",
    "NaiveBaseline": "Frequency-based most common term prediction",
    "FoldseekBaseline": "Structure-based alignment with Foldseek",
    "LabelDiffusionBaseline": "Label diffusion over the hit graph of any of the aligners above"
}
```

**Baseline Architecture**:

```python
class AlignmentBasedBaseline(Baseline):
    """Base class for alignment-based methods."""
    
    def train(self, train_dataset: ProteinDataset) -> None:
        # Keep the training records and build the search database
        self.train_records = train_dataset.records
        self._build_database(train_dataset)
        
    def predict_with_scores(self, protein_id: str, record: ProteinRecord) -> List[Tuple[str, float]]:
        # 1. Search the query sequence against the training database
        hits = self._convert_hits(self._run_alignment_search(record.sequence, protein_id))
        
        # 2. Score the GO terms of the hits with the configured scoring scheme
        return [(ts.term, ts.score) for ts in self._score(hits)]
```

**Scoring Schemes** (`profuse/models/baselines/scoring.py`), for example:
```python
scoring_schemes = {
    "best_hit": "Transfer from top alignment hit",
    "bitscore": "Weight by alignment bit score",
    "bitscore_identity": "Weight by bit score × sequence identity"
}
```

**Training Script**:

`profuse baseline` (`python -m profuse.baseline`) trains and runs a baseline from the Hydra configuration `profuse/conf/baseline.yaml`:

```bash
# Train and evaluate mode
profuse baseline \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=train_eval \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/MFO/mmseqs2 \
    output_dir=predictions/mmseqs2/cafa5

# Inference mode on external FASTA
profuse baseline \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=inference \
    dataset.fasta_path="sequences.fasta" \
    baseline.baseline_type=mmseqs2 \
    baseline.work_dir=models/cafa5/MFO/mmseqs2 \
    output_dir=predictions/mmseqs2/inference
```

### Benchmark Datasets

Benchmarks are registered datasets with standardized evaluation protocols, managed within the data module:

```python
# profuse/data/benchmarks/registry.py; the built-in entries are registered in builtin.py
@dataclass(frozen=True)
class BenchmarkSpec:
    name: str                            # e.g. "cafa5", "blast_knn", "profuse-cafa5"
    url: str
    extracted_dir: str
    expected_size: Optional[int] = None  # bytes
    description: str = ""
    format: Optional[str] = None         # e.g. "cafa5", "blast_knn", "pdbch", "split_proteins"
    loader_fn: Optional[Callable] = None

benchmark_registry.register(BenchmarkSpec(
    name="cafa5",
    url="...",
    extracted_dir="cafa-5-protein-function-prediction",
    description="CAFA5 benchmark dataset",
    format="cafa5",
    loader_fn=load_cafa5,
))
```

**Components:**
- **Registry**: benchmark specifications
- **Downloaders**: download of registered benchmarks
- **Format Parsers**: benchmark-specific data formats (CAFA5, PDBch, JSON)
- **CLI**: `profuse benchmark list/show/run` commands
- **Bundled Ontologies**: GO ontology and IA files used in evaluation

**Benchmarking Workflow**:
1. **Train baseline** on benchmark training set using `profuse baseline`
2. **Generate predictions** for test set
3. **Collect predictions** for multiple GO aspects using `profuse collect-predictions`
4. **Evaluate** using `profuse benchmark run` with bundled GO ontology and IA files
5. **Compare** methods on the same metrics

## Command-Line Interface (CLI)

Commands of the CLI (`profuse/cli.py`):

```bash
# Main CLI commands
profuse_commands = {
    "download-dataset": "Download UniProt, GO, GOA, PDB, benchmarks",
    "create-dataset": "Build custom protein datasets with filtering",
    "create-split": "Create train/val/test splits with various strategies",
    "train": "Train a neural model (Hydra overrides, as python -m profuse.train)",
    "inference": "Predict with a trained model (Hydra overrides, as python -m profuse.inference)",
    "ensemble": "Combine prediction files (Hydra overrides, as python -m profuse.ensemble)",
    "embed": "Compute embeddings (Hydra overrides, as python -m profuse.embed_protein)",
    "baseline": "Run an alignment or naive baseline (Hydra overrides, as python -m profuse.baseline)",
    "train-baseline": "Train and evaluate baseline models",
    "evaluate": "Evaluate predictions against ground truth",
    "plot-pr-curves": "Plot precision-recall curves from saved evaluation results",
    "benchmark": "Work with registered benchmark datasets",
    "collect-predictions": "Combine multi-aspect predictions",
    "embeddings": "Manage precomputed embedding artifacts (push, push-parquet)",
    "models": "Manage trained model artifacts (push)"
}

# Benchmark subcommands
benchmark_subcommands = {
    "list": "Show all registered benchmarks",
    "show": "Display benchmark details",
    "run": "Evaluate predictions on a benchmark"
}
```

The Hydra commands (`train`, `inference`, `ensemble`, `embed`, `baseline`) pass their arguments unchanged to the module, so they take Hydra overrides, `--cfg job` and `-m`; `--help` prints the Hydra help. Every other command takes `--help`. For usage, see the [Quick Start Guide](quickstart.md).

## Configuration System

Models are composed from Hydra configs, for example `profuse/conf/model/default_model.yaml` with its pooling and head defaults (`pooling/mean.yaml`, `prediction_head/default.yaml`) filled in:

```yaml
_target_: profuse.models.base_model.BaseModel

protein_encoder:
  _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
  model: ESM-2-8M
  path: ~/.cache/profuse/esm

pooling:
  _target_: profuse.models.pooling.base.MeanPooling

heads:
  _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
  input_dim: 320
  output_dim: ${dataset.num_classes}
  hidden_dims: [256, 128]
  dropout: 0.1
  activation: relu

go_encoder: null
fusion: null
```

## Evaluation Module Architecture

The evaluation module (`profuse/evaluation/`) computes metrics, validates inputs and writes reports.

### Metrics

```python
evaluation_metrics = {
    "Fmax": "Maximum F1-score across probability thresholds",
    "AUPR": "Area under precision-recall curve",
    "AUC": "Area under ROC curve", 
    "Smin": "Semantic distance-based evaluation using GO hierarchy",
    "Coverage": "Fraction of proteins with at least one prediction",
    "Precision": "True positives / (True positives + False positives)",
    "Recall": "True positives / (True positives + False negatives)"
}
```

`MetricsCalculator` (`profuse/evaluation/metrics_calculator.py`) computes them; `Evaluator` (`profuse/evaluation/evaluator.py`) runs the evaluation.

## Extension Points

### Adding Custom Encoders

```python
class CustomProteinEncoder(BaseProteinEncoder):
    def __init__(self, **kwargs):
        super().__init__()
        # Custom initialization
        
    def forward(self, protein_input: BatchProteinInput):
        # Custom encoding logic
        return BatchResidueEmbeddingOutput(...)
```

### Adding Data Loaders

```python
from profuse.data.io.loader_registry import register_loader

@register_loader("custom_format")
def load_custom_format(path: str) -> ProteinDataset:
    # Custom data loading logic
    return ProteinDataset(...)
```

`ProteinDatasetManager(format="custom_format", ...)` then loads datasets with this function.
