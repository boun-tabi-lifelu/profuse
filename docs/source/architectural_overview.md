# Architectural Overview

ProFuSE is built on a modular, extensible architecture that separates concerns across three main modules: **Data Management**, **Model Architecture**, and **Evaluation Framework**. This design promotes reproducibility, enables easy experimentation, and supports both research and production use cases.

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                ProFuSE Framework                                 │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────────────┐  │
│  │   Data Module  │  │  Models Module │  │         Evaluation Module          │  │
│  │                │  │                │  │                                    │  │
│  │ • Downloaders  │─▶│ • Encoders     │─▶│ • Evaluator (CAFA-compliant)       │  │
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

## Core Design Principles

**Modularity**: Each component has a well-defined interface and can be swapped independently

**Extensibility**: New encoders, pooling methods, and evaluation metrics can be added without modifying core code

**Reproducibility**: Configuration-driven approach ensures experiments can be exactly replicated

**Scalability**: Supports both single-protein inference and large-scale batch processing

**Standards Compliance**: Implements CAFA evaluation protocols and GO ontology standards

## Data Module Architecture

The data module (`profuse/data/`) handles the complete data pipeline from raw sources to model-ready datasets.

### Data Sources & Integration

```python
# Supported data sources
data_sources = {
    "UniProt": "Protein sequences and functional annotations",
    "PDB": "Experimental protein structures", 
    "AlphaFold DB": "AI-predicted protein structures",
    "Gene Ontology": "Hierarchical functional classifications",
    "CAFA": "Benchmark evaluation datasets",
    "Benchmarks": "Registered datasets with standardized evaluation protocols"
    "Custom": "User-provided datasets"
}
```

### Dataset Management (ProteinDatasetManager)

The `ProteinDatasetManager` orchestrates the complete data lifecycle:

- **Download**: Automated retrieval from multiple sources
- **Loading**: Format-specific parsers (CAFA5, PDBch, JSON)
- **Filtering**: GO evidence codes, quality metrics, completeness
- **Validation**: Data integrity and format compliance
- **Caching**: Efficient storage and retrieval of processed datasets

### Dataset Splitting Strategies

ProFuSE implements multiple splitting strategies to ensure fair evaluation:

```python
splitting_strategies = {
    "random": "Standard random partitioning",
    "temporal": "Time-based splits using release dates",
    "species": "Organism-based splits for cross-species evaluation", 
    "sequence_similarity": "CD-HIT clustering by sequence similarity",
    "structural_similarity": "Foldseek clustering by structural similarity"
}
```

### Data Schema

The framework uses standardized data schemas for interoperability:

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

The models module (`profuse/models/`) provides a flexible, component-based architecture for protein function prediction. It serves two main purposes:

1. **Framework for Custom Models**: Extensible components for researchers to build their own methods
2. **Reference Implementations**: Pre-implemented baseline models for benchmarking comparisons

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
        │               ┌─────────────────┐             │
        │               │   GO Encoder    │             │
        │               │                 │             │
        └──────────────▶│ • GO-ESM        │─────────────┘
                        │ • Custom        │
                        └─────────────────┘
                                │
                        ┌─────────────────┐
                        │ Fusion Module   │
                        │                 │
                        │ • Cross-Attn    │
                        │ • AdaAF         │
                        │ • Late Fusion   │
                        │ • Custom        │
                        └─────────────────┘
```

### BaseModel Architecture

The `BaseModel` class orchestrates the complete forward pass:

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

**Protein Encoders** transform raw protein data into numerical representations:

```python
class BaseProteinEncoder(nn.Module):
    @abstractmethod
    def forward(self, protein_input: BatchProteinInput) -> BatchEmbeddingOutput:
        pass

# Available encoders:
encoders = {
    "ESMProteinEncoder": "ESM-2 language model (8M, 35M, 150M, 650M, 3B)",
    "InterPLMEncoder": "InterPLM protein language model", 
    "StructureEncoder": "3D structure-based encoding",
    "MultiModalEncoder": "Combined sequence + structure"
}
```

**GO Encoders** handle Gene Ontology term representations for multi-modal learning:

```python
class BaseGOEncoder(nn.Module):
    @abstractmethod  
    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        pass
```

### Pooling Strategies

Pooling modules aggregate residue-level representations to protein-level:

```python
pooling_methods = {
    "MeanPooling": "Simple mean aggregation",
    "MaxPooling": "Maximum value aggregation", 
    "SumPooling": "Sum aggregation",
    "AttentionPooling": "Learned attention weights",
    "CustomPooling": "User-defined strategies"
}
```

### Fusion Mechanisms

Fusion modules combine information from different modalities:

```python
fusion_types = {
    "early": "Pre-pooling feature fusion",
    "late": "Post-pooling feature fusion", 
    "crossmodal": "Cross-attention between protein and GO",
    "AdaAF": "Adaptive feature fusion",
    "custom": "User-defined fusion strategies"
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

ProFuSE includes implementations of traditional alignment-based methods that serve as reference baselines for benchmarking novel approaches. These are located in `profuse/models/baselines/`.

```python
# Alignment-based baseline implementations
baseline_methods = {
    "BlastBaseline": "BLAST-based k-NN function transfer",
    "DiamondBaseline": "DIAMOND-based k-NN function transfer",
    "MMSeqs2Baseline": "MMseqs2-based k-NN function transfer",
    "NaiveBaseline": "Frequency-based most common term prediction",
    "FoldseekBaseline": "Structure-based alignment with Foldseek"
}
```

**Baseline Architecture**:

```python
class AlignmentBasedBaseline(Baseline):
    """Base class for alignment-based methods."""
    
    def train(self, dataset: ProteinDataset):
        # Build database from training sequences
        self._build_database(dataset)
        
    def predict(self, query_sequences: List[str]) -> List[Prediction]:
        # 1. Run alignment search
        hits = self._run_alignment(query_sequences)
        
        # 2. Score and transfer GO terms from hits
        predictions = self._transfer_annotations(hits)
        
        return predictions
```

**Scoring Schemes**:
```python
scoring_schemes = {
    "best_hit": "Transfer from top alignment hit",
    "bitscore": "Weight by alignment bit score",
    "bitscore_identity": "Weight by bit score × sequence identity"
}
```

**Training Script**:

Baselines are trained using `profuse/baseline.py` with Hydra configuration:

```bash
# Train and evaluate mode
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=train_eval \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/MFO/mmseqs2 \
    output_dir=predictions/mmseqs2/cafa5

# Inference mode on external FASTA
python profuse/baseline.py \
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
# Located in profuse/data/benchmarks/
benchmark_registry = {
    "cafa5": {
        "description": "Critical Assessment of Functional Annotation 5",
        "url": "...",
        "format": "cafa5",
        "bundled_files": ["go-basic.obo", "IA.txt"]  # For consistent evaluation
    },
    "blast_knn": {
        "description": "BlastKNN benchmark dataset", 
        "url": "...",
        "format": "standard"
    },
    "profuse-cafa5": {
        "description": "ProFuSE curated CAFA5 dataset",
        "url": "...",
        "format": "json"
    }
}
```

**Key Features:**
- **Registry System**: Predefined benchmark specifications
- **Specialized Downloaders**: Automated acquisition from official sources  
- **Format Parsers**: Handle benchmark-specific data formats (CAFA5, PDBch, JSON)
- **CLI Integration**: `profuse benchmark list/show/run` commands
- **Bundled Ontologies**: Include GO ontology and IA files for reproducible evaluation

**Benchmarking Workflow**:
1. **Train baseline** on benchmark training set using `python profuse/baseline.py`
2. **Generate predictions** for test set
3. **Collect predictions** for multiple GO aspects using `profuse collect-predictions`
4. **Evaluate** using `profuse benchmark run` with bundled GO ontology and IA files
5. **Compare** performance across different methods using standardized metrics

## Command-Line Interface (CLI)

ProFuSE provides a comprehensive CLI (`profuse/cli.py`) for all major operations:

```bash
# Main CLI commands
profuse_commands = {
    "download-dataset": "Download UniProt, GO, GOA, PDB, benchmarks",
    "create-dataset": "Build custom protein datasets with filtering",
    "create-split": "Create train/val/test splits with various strategies",
    "train-baseline": "Train alignment-based baseline models (legacy)",
    "evaluate": "Evaluate predictions against ground truth",
    "benchmark": "Work with registered benchmark datasets",
    "collect-predictions": "Combine multi-aspect predictions"
}

# Benchmark subcommands
benchmark_subcommands = {
    "list": "Show all registered benchmarks",
    "show": "Display benchmark details",
    "run": "Evaluate predictions on a benchmark"
}
```

**CLI Design Principles:**
- **Intuitive**: Simple, verb-noun command structure
- **Composable**: Commands work together in pipelines
- **Documented**: Built-in help for all commands and options
- **Validated**: Parameter validation before execution
- **Reproducible**: Explicit versioning and configuration

For detailed usage, see the [Quick Start Guide](quickstart.md).

## Configuration System

ProFuSE uses Hydra for hierarchical configuration management:

```yaml
# model/esm_classifier.yaml
_target_: profuse.models.base_model.BaseModel

protein_encoder:
  _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
  model: ESM-2-8M
  path: ~/.cache/profuse/esm

pooling:
  _target_: profuse.models.pooling.base.MeanPooling

heads:
  - _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
    input_dim: 320
    output_dim: ${dataset.num_classes}
    hidden_dims: [100, 100]
    dropout: 0.1

go_encoder: null
fusion: null
```

## Evaluation Module Architecture

The evaluation module (`profuse/evaluation/`) provides comprehensive assessment capabilities aligned with community standards, focusing purely on metrics calculation, validation, and reporting.

### Metrics Framework

ProFuSE implements a comprehensive suite of evaluation metrics commonly used in protein function prediction:

```python
evaluation_metrics = {
    "Fmax": "Maximum F1-score across probability thresholds",
    "AUPR": "Area under precision-recall curve",
    "AUC": "Area under ROC curve", 
    "Smin": "Semantic distance-based evaluation using GO hierarchy",
    "Coverage": "Fraction of proteins with at least one prediction",
    "Precision": "True positives / (True positives + False positives)",
    "Recall": "True positives / (True positives + False negatives)",
    "Specificity": "True negatives / (True negatives + False positives)"
}
```

### Hierarchical Evaluation

Unlike traditional classification tasks, protein function prediction must respect the hierarchical structure of Gene Ontology:

```python
class HierarchicalEvaluator:
    def __init__(self, go_ontology):
        self.ontology = go_ontology
        self.true_path_rule = True  # Enforce GO true path rule
    
    def propagate_predictions(self, predictions):
        # Propagate predictions up the GO hierarchy
        return propagated_predictions
    
    def calculate_hierarchical_metrics(self, predictions, targets):
        # Account for parent-child relationships in evaluation
        return hierarchical_scores
```

### CAFA Compliance

ProFuSE implements CAFA (Critical Assessment of Functional Annotation) evaluation protocols:

```python
class CAFAEvaluator:
    def calculate_fmax(self, predictions, targets, thresholds):
        # Calculate F1-score across multiple thresholds
        # Return maximum F1 and corresponding threshold
        
    def calculate_smin(self, predictions, targets, go_ontology):
        # Semantic similarity-based evaluation
        # Uses information content of GO terms
        
    def evaluate_cafa_style(self, predictions, benchmark):
        # Full CAFA evaluation protocol
        return cafa_results
```

### Evaluation Pipeline

The evaluation pipeline provides a standardized workflow for assessment:

```python
class ProteinFunctionEvaluator:
    def __init__(self, go_ontology, evaluation_mode="cafa"):
        self.ontology = go_ontology
        self.mode = evaluation_mode
        
    def evaluate(self, predictions, ground_truth):
        # 1. Input validation and preprocessing
        validated_data = self._validate_inputs(predictions, ground_truth)
        
        # 2. Hierarchy-aware prediction propagation
        propagated_preds = self._propagate_predictions(validated_data)
        
        # 3. Metric calculation with statistical testing
        metrics = self._calculate_metrics(propagated_preds, ground_truth)
        
        # 4. Report generation and visualization
        report = self._generate_report(metrics)
        
        return EvaluationResults(metrics=metrics, report=report)
```

### Statistical Analysis

ProFuSE includes statistical analysis capabilities for robust evaluation:

```python
class StatisticalAnalyzer:
    def bootstrap_confidence_intervals(self, predictions, targets, n_bootstrap=1000):
        # Bootstrap resampling for confidence intervals
        
    def mcnemar_test(self, predictions_a, predictions_b, targets):
        # Statistical significance testing between methods
        
    def perform_significance_testing(self, results_dict):
        # Comprehensive statistical analysis
        return statistical_report
```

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

### Adding Custom Metrics

```python
class CustomMetric(BaseMetric):
    def calculate(self, predictions, targets, **kwargs):
        # Custom metric implementation
        return metric_value
```

### Adding Data Loaders

```python
def load_custom_format(path: Path) -> ProteinDataset:
    # Custom data loading logic
    return ProteinDataset(...)

# Register with loader registry
register_loader("custom_format", load_custom_format)
```

## Performance Considerations

**Memory Management**: Efficient handling of large protein datasets and embeddings

**Batch Processing**: Optimized batch sizes for different model components

**Caching**: Smart caching of embeddings and processed datasets

**GPU Utilization**: Efficient tensor operations and memory usage

**Parallel Processing**: Multi-worker data loading and distributed training support

This architecture enables ProFuSE to serve as a comprehensive platform for protein function prediction research while maintaining the flexibility needed for novel method development and evaluation.