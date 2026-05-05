from profuse.data.benchmarks.registry import BenchmarkSpec, benchmark_registry
from profuse.data.io.cafa import load_cafa5, load_cafa6, load_cafa3
from profuse.data.io.blastknn import load_blastknn
from profuse.data.io.pdbch import load_pdbch    



# Register built-in benchmarks (can be placed in a module import side-effect)
benchmark_registry.register(BenchmarkSpec(
    name="cafa5",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/cafa-5-protein-function-prediction.zip",
    expected_size=110 * 1024 * 1024,
    extracted_dir="cafa-5-protein-function-prediction",
    description="CAFA5 benchmark dataset",
    format="cafa5",
    loader_fn=load_cafa5,
))

benchmark_registry.register(BenchmarkSpec(
    name="blast_knn",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/blast-knn-benchmark.zip",
    expected_size=45 * 1024 * 1024,
    extracted_dir="sequence",
    description="BlastKNN dataset",
    format="blast_knn", 
    loader_fn=load_blastknn
))

benchmark_registry.register(BenchmarkSpec(
    name="cafa6",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/cafa-6-protein-function-prediction.zip",
    expected_size=85 * 1024 * 1024,
    extracted_dir="cafa-6-protein-function-prediction",
    description="CAFA6 benchmark dataset",
    format="cafa6",
    loader_fn=load_cafa6,  # We should call cafa5 loader for cafa6 but there are some differences in datasets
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
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/cafa-3-protein-function-prediction.zip",
    expected_size=85 * 1024 * 1024,
    extracted_dir="cafa-3-protein-function-prediction",
    description="CAFA3 benchmark dataset",
    format="cafa3",
    loader_fn=load_cafa3, 
))

benchmark_registry.register(BenchmarkSpec(
    name="cafa4",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/cafa-4-protein-function-prediction.zip",
    expected_size=80 * 1024 * 1024,
    extracted_dir="cafa-4-protein-function-prediction",
    description="CAFA4 benchmark dataset",
    format="cafa4",
    loader_fn=None,  # We should implement new loaders since structure is quite different
))


benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3.zip",
    expected_size=65 * 1024 * 1024,
    extracted_dir="profuse-cafa3",
    description="profuse CAFA3 benchmark",
    format="split_proteins",
    loader_fn=None,  
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3-l-min10",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3-L-min10.zip",
    expected_size=42.1 * 1024 * 1024,
    extracted_dir="profuse-cafa3-l-min10",
    description="profuse CAFA3 dataset filtered labels with at least 10 annotations",
    format="split_proteins",
    loader_fn=None,  
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3-l-min10_random_tv",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3-l-min10_random_tv.zip",
    expected_size=42.4 * 1024 * 1024,
    extracted_dir="profuse-cafa3-l-min10_random_tv",
    description="profuse CAFA3 min10 dataset with preserved-test random train/val split",
    format="split_proteins",
    loader_fn=None,
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3-l-min10_seqsim_s30_tv",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3-l-min10_seqsim_s30_tv.zip",
    expected_size=34 * 1024 * 1024,
    extracted_dir="profuse-cafa3-l-min10_seqsim_s30_tv",
    description="profuse CAFA3 min10 dataset with preserved-test sequence-similarity train/val split at 30% identity",
    format="split_proteins",
    loader_fn=None,
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3-l-min50",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3-L-min50.zip",
    expected_size=41.4 * 1024 * 1024,
    extracted_dir="profuse-cafa3-l-min50",
    description="profuse CAFA3 dataset filtered labels with at least 50 annotations",
    format="split_proteins",
    loader_fn=None,  
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3-l-min50_random_tv",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3-l-min50_random_tv.zip",
    expected_size=41.8 * 1024 * 1024,
    extracted_dir="profuse-cafa3-l-min50_random_tv",
    description="profuse CAFA3 min50 dataset with preserved-test random train/val split",
    format="split_proteins",
    loader_fn=None,
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa3-l-min50_seqsim_s30_tv",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa3-l-min50_seqsim_s30_tv.zip",
    expected_size=33.4 * 1024 * 1024,
    extracted_dir="profuse-cafa3-l-min50_seqsim_s30_tv",
    description="profuse CAFA3 min50 dataset with preserved-test sequence-similarity train/val split at 30% identity",
    format="split_proteins",
    loader_fn=None,
))

# benchmark_registry.register(BenchmarkSpec(
#     name="profuse-cafa5-unfiltered",
#     url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa5.zip",
#     expected_size=65 * 1024 * 1024,
#     extracted_dir="profuse-cafa5-unfiltered",
#     description="profuse CAFA5 benchmark dataset unfiltered",
#     format="profuse-cafa5-unfiltered",
#     loader_fn=None,  
# ))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa5",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa5-new.zip",
    expected_size=60 * 1024 * 1024,
    extracted_dir="profuse-cafa5",
    description="profuse CAFA5 benchmark dataset",
    format="profuse-cafa5",
    loader_fn=None,  
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa5-new",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa5-new.zip",
    expected_size=70 * 1024 * 1024,
    extracted_dir="profuse-cafa5-new",
    description="profuse CAFA5 benchmark dataset - new version",
    format="profuse-cafa5",
    loader_fn=None,  
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa5-l-min10",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa5-l-min10.zip",
    expected_size=73.3 * 1024 * 1024,
    extracted_dir="profuse-cafa5-l-min10",
    description="profuse CAFA5 dataset filtered labels with at least 10 annotations",
    format="hdf5",
    loader_fn=None,
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-cafa5-l-min50",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-cafa5-l-min50.zip",
    expected_size=66.5 * 1024 * 1024,
    extracted_dir="profuse-cafa5-l-min50",
    description="profuse CAFA5 dataset filtered labels with at least 50 annotations",
    format="split_proteins",
    loader_fn=None,
))


benchmark_registry.register(BenchmarkSpec(
    name="profuse-blastknn-unpropagated",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-blastknn.zip",
    expected_size=52 * 1024 * 1024,
    extracted_dir="profuse-blastknn",
    description="profuse BlastKNN dataset - unpropagated",
    format="split_proteins", 
    loader_fn=None
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-blastknn",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-blastknn-propagated.zip",
    expected_size=65 * 1024 * 1024,
    extracted_dir="profuse-blastknn",
    description="profuse BlastKNN dataset - propagated",
    format="split_proteins", 
    loader_fn=None
))

benchmark_registry.register(BenchmarkSpec(
    name="profuse-blastknn-new",
    url="https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/profuse-blastknn-new.zip",
    expected_size=65 * 1024 * 1024,
    extracted_dir="profuse-blastknn-new",
    description="profuse BlastKNN dataset - propagated with similarity buckets",
    format="split_proteins",
    loader_fn=None,
))
