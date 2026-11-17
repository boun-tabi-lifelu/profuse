from profuse.data.benchmarks.registry import BenchmarkSpec, benchmark_registry
from profuse.data.io.cafa import load_cafa5, load_cafa3
from profuse.data.io.blastknn import load_blastknn
from profuse.data.io.pdbch import load_pdbch    



# Benchmark archives are downloaded from the Hugging Face dataset repository
# lifelu/profuse-datasets: the released profuse benchmarks at its root, and the
# other benchmark archives (CAFA 3-6, BLAST-KNN) under other_benchmarks/.
PROFUSE_DATASETS_REPO = "lifelu/profuse-datasets"
PROFUSE_DATASETS_URL = f"https://huggingface.co/datasets/{PROFUSE_DATASETS_REPO}/resolve/main"
OTHER_BENCHMARKS_URL = f"{PROFUSE_DATASETS_URL}/other_benchmarks"

# Register built-in benchmarks (can be placed in a module import side-effect)
benchmark_registry.register(BenchmarkSpec(
    name="cafa5",
    url=f"{OTHER_BENCHMARKS_URL}/cafa-5-protein-function-prediction.zip",
    expected_size=110 * 1024 * 1024,
    extracted_dir="cafa-5-protein-function-prediction",
    description="CAFA5 benchmark dataset",
    format="cafa5",
    loader_fn=load_cafa5,
))

benchmark_registry.register(BenchmarkSpec(
    name="blast_knn",
    url=f"{OTHER_BENCHMARKS_URL}/blast-knn-benchmark.zip",
    expected_size=45 * 1024 * 1024,
    extracted_dir="sequence",
    description="BlastKNN dataset",
    format="blast_knn", 
    loader_fn=load_blastknn
))

# Official CAFA6 data converted to the split format by experiments/scripts/prepare_cafa6.py:
# Kaggle training set plus the May 2026 ground truth (NK/LK/PK test subsets).
benchmark_registry.register(BenchmarkSpec(
    name="cafa6",
    url=f"{OTHER_BENCHMARKS_URL}/cafa6.zip",
    expected_size=90 * 1024 * 1024,
    extracted_dir="cafa6",
    description="CAFA6 benchmark dataset (official training set and May 2026 ground truth)",
    format="split_proteins",
    loader_fn=None,
))

benchmark_registry.register(BenchmarkSpec(
    name="pdbch",
    url="https://zenodo.org/records/6622158/files/GeneOntology.zip",
    expected_size=45 * 1024 * 1024,
    extracted_dir="GeneOntology",
    description="PDBCH dataset",
    format="pdbch", 
    loader_fn=load_pdbch
))

benchmark_registry.register(BenchmarkSpec(
    name="cafa3",
    url=f"{OTHER_BENCHMARKS_URL}/cafa-3-protein-function-prediction.zip",
    expected_size=85 * 1024 * 1024,
    extracted_dir="cafa-3-protein-function-prediction",
    description="CAFA3 benchmark dataset",
    format="cafa3",
    loader_fn=load_cafa3, 
))

benchmark_registry.register(BenchmarkSpec(
    name="cafa4",
    url=f"{OTHER_BENCHMARKS_URL}/cafa-4-protein-function-prediction.zip",
    expected_size=80 * 1024 * 1024,
    extracted_dir="cafa-4-protein-function-prediction",
    description="CAFA4 benchmark dataset",
    format="cafa4",
    loader_fn=None,  # We should implement new loaders since structure is quite different
))


# The released profuse benchmarks: one archive per benchmark at the root of the
# dataset repository. Each archive unpacks to a directory of its name. All archives of a family (profuse-cafa5, profuse-cafa3) share the
# same test set, which is not restricted to the label space of the variant.
# (name, lower bound of the archive size in MB, format, description)
_PROFUSE_RELEASES = [
    ("profuse-cafa5", 60, "profuse-cafa5",
     "profuse-cafa5: temporal benchmark built from UniProt-GOA in the style of CAFA 5, all GO terms"),
    ("profuse-cafa5-L-min10", 60, "split_proteins",
     "profuse-cafa5, label space of GO terms with a minimum annotation support of 10 proteins"),
    ("profuse-cafa5-L-min50", 60, "split_proteins",
     "profuse-cafa5, label space of GO terms with a minimum annotation support of 50 proteins"),
    ("profuse-cafa5-L-min10_random_tv", 60, "split_proteins",
     "profuse-cafa5 min10 with a random 90/10 train/validation split of the training proteins"),
    ("profuse-cafa5-L-min10_seqsim_s30_tv", 60, "split_proteins",
     "profuse-cafa5 min10 with a 30% sequence-identity 90/10 train/validation split of the training proteins"),
    ("profuse-cafa3-L-min10", 35, "split_proteins",
     "profuse-cafa3 (CAFA 3 benchmark), label space of GO terms with a minimum annotation support of 10 proteins"),
    ("profuse-cafa3-L-min50", 35, "split_proteins",
     "profuse-cafa3 (CAFA 3 benchmark), label space of GO terms with a minimum annotation support of 50 proteins"),
    ("profuse-cafa3-L-min10_random_tv", 35, "split_proteins",
     "profuse-cafa3 min10 with a random 90/10 train/validation split of the training proteins"),
    ("profuse-cafa3-L-min10_seqsim_s30_tv", 35, "split_proteins",
     "profuse-cafa3 min10 with a 30% sequence-identity 90/10 train/validation split of the training proteins"),
    ("profuse-cafa3-L-min50_random_tv", 35, "split_proteins",
     "profuse-cafa3 min50 with a random 90/10 train/validation split of the training proteins"),
    ("profuse-cafa3-L-min50_seqsim_s30_tv", 35, "split_proteins",
     "profuse-cafa3 min50 with a 30% sequence-identity 90/10 train/validation split of the training proteins"),
    ("cafa5-official-nklk", 5, "split_proteins",
     "Official CAFA 5 No-knowledge / Limited-knowledge ground truth in the profuse layout (test split only)"),
]

for _name, _size_mb, _format, _description in _PROFUSE_RELEASES:
    benchmark_registry.register(BenchmarkSpec(
        name=_name,
        url=f"{PROFUSE_DATASETS_URL}/{_name}.zip",
        expected_size=_size_mb * 1024 * 1024,
        extracted_dir=_name,
        description=_description,
        format=_format,
        loader_fn=None,
    ))


benchmark_registry.register(BenchmarkSpec(
    name="profuse-blastknn-unpropagated",
    url=f"{OTHER_BENCHMARKS_URL}/profuse-blastknn.zip",
    expected_size=52 * 1024 * 1024,
    extracted_dir="profuse-blastknn",
    description="profuse BlastKNN dataset - unpropagated",
    format="blast_knn", 
    loader_fn=None
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-blastknn",
    url=f"{OTHER_BENCHMARKS_URL}/profuse-blastknn-propagated.zip",
    expected_size=65 * 1024 * 1024,
    extracted_dir="profuse-blastknn",
    description="profuse BlastKNN dataset - propagated",
    format="blast_knn", 
    loader_fn=None
))
