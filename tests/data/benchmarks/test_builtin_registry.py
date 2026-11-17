"""The built-in benchmarks are downloaded from the Hugging Face dataset repository."""

import pytest

from profuse.data.benchmarks import builtin  # noqa: F401  (registers the built-in benchmarks)
from profuse.data.benchmarks.registry import benchmark_registry

RELEASE_URL = "https://huggingface.co/datasets/lifelu/profuse-datasets/resolve/main"
RELEASES = [
    "profuse-cafa5",
    "profuse-cafa5-L-min10",
    "profuse-cafa5-L-min50",
    "profuse-cafa5-L-min10_random_tv",
    "profuse-cafa5-L-min10_seqsim_s30_tv",
    "profuse-cafa3-L-min10",
    "profuse-cafa3-L-min50",
    "profuse-cafa3-L-min10_random_tv",
    "profuse-cafa3-L-min10_seqsim_s30_tv",
    "profuse-cafa3-L-min50_random_tv",
    "profuse-cafa3-L-min50_seqsim_s30_tv",
    "cafa5-official-nklk",
]


@pytest.mark.parametrize("name", RELEASES)
def test_release_is_downloaded_from_the_dataset_repository(name: str) -> None:
    spec = benchmark_registry.get(name)
    # each archive is <name>.zip and unpacks to a directory of its name
    assert spec.url == f"{RELEASE_URL}/{name}.zip"
    assert spec.extracted_dir == name
    assert spec.loader_fn is None
    assert spec.expected_size and spec.expected_size > 0


def test_release_names_are_registered_in_lower_case() -> None:
    # `profuse download-dataset --benchmark` lower-cases the names it is given
    names = set(benchmark_registry.names())
    assert {name.lower() for name in RELEASES} <= names


def test_release_formats() -> None:
    # the unfiltered benchmark keeps its own loader; the label-space variants use the generic split layout
    assert benchmark_registry.get("profuse-cafa5").format == "profuse-cafa5"
    for name in RELEASES:
        if name != "profuse-cafa5":
            assert benchmark_registry.get(name).format == "split_proteins"


OTHER_BENCHMARKS = {
    "cafa5": "cafa-5-protein-function-prediction.zip",
    "cafa3": "cafa-3-protein-function-prediction.zip",
    "cafa4": "cafa-4-protein-function-prediction.zip",
    "cafa6": "cafa-6-protein-function-prediction.zip",
    "blast_knn": "blast-knn-benchmark.zip",
    "profuse-blastknn-unpropagated": "profuse-blastknn.zip",
    "profuse-blastknn": "profuse-blastknn-propagated.zip",
}


@pytest.mark.parametrize("name,archive", sorted(OTHER_BENCHMARKS.items()))
def test_other_benchmark_is_downloaded_from_the_dataset_repository(name: str, archive: str) -> None:
    assert benchmark_registry.get(name).url == f"{RELEASE_URL}/other_benchmarks/{archive}"


def test_every_benchmark_archive_has_one_home() -> None:
    # PDBch comes from the DeepFRI Zenodo record; everything else from the dataset repository
    for name in benchmark_registry.names():
        url = benchmark_registry.get(name).url
        if name == "pdbch":
            assert url.startswith("https://zenodo.org/")
        else:
            assert url.startswith(RELEASE_URL + "/"), (name, url)
