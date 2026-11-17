"""Tests for experiments/scripts/prepare_cafa6.py on stand-in CAFA6 files (no network)."""

import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.evaluation.test_subsets import TestSubsetManifest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "scripts"))
import prepare_cafa6  # noqa: E402

HEADER = "EntryID\tterm\taspect\n"
OBO = """format-version: 1.2

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0003824
name: catalytic activity
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0005575
name: cellular_component
namespace: cellular_component

[Term]
id: GO:0005737
name: cytoplasm
namespace: cellular_component
is_a: GO:0005575

[Term]
id: GO:0000001
name: old term
namespace: biological_process
is_obsolete: true

[Typedef]
id: part_of
name: part of
"""


def _write_kaggle(root: Path) -> Path:
    (root / "Train").mkdir(parents=True)
    (root / "Test").mkdir()
    (root / "Train" / "train_sequences.fasta").write_text(
        ">sp|P00001|A_HUMAN Train protein OX=9606\nMKTRAIN\n"
        ">sp|P00003|C_HUMAN PK protein OX=9606\nMKPARTIAL\n"
    )
    (root / "Train" / "train_terms.tsv").write_text(HEADER + "P00001\tGO:0003824\tF\nP00003\tGO:0005737\tC\n")
    (root / "Train" / "train_taxonomy.tsv").write_text("P00001\t9606\nP00003\t9606\n")
    (root / "Test" / "testsuperset.fasta").write_text(
        ">P00001\t9606\nMKTRAIN\n"
        ">N00001\t9606\nMKNOKNOW\n"
        ">L00002\t9606\nMKLIMITED\n"
        ">P00003\t9606\nMKPARTIAL\n"
        ">X00004\t9606\nMKNONE\n"
    )
    (root / "go-basic.obo").write_text(OBO)
    (root / "IA.tsv").write_text("GO:0003674\t0.0\n")
    return root


def _write_figshare(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "May2026_groundtruth_NK.tsv").write_text(HEADER + "N00001\tGO:0003824\tF\n")
    # L00002 is LK in BPO and PK in CCO
    (root / "May2026_groundtruth_LK.tsv").write_text(HEADER + "L00002\tGO:0008150\tP\n")
    (root / "May2026_groundtruth_PK.tsv").write_text(
        HEADER + "P00003\tGO:0005737\tC\nP00003\tGO:0005737\tC\nL00002\tGO:0005737\tC\n"
    )
    (root / "May2026_groundtruth_PK_known.tsv").write_text(HEADER + "P00003\tGO:0005575\tC\nL00002\tGO:0005575\tC\n")
    (root / "May2026_groundtruth_terms_of_interest.txt").write_text("GO:0003674\nGO:0003824\nGO:0008150\nGO:0005575\n")
    (root / "go-basic.obo").write_text(OBO)
    (root / "IA.tsv").write_text("GO:0003674\t0.0\nGO:0003824\t1.5\n")
    return root


@pytest.fixture
def converted(tmp_path):
    kaggle = _write_kaggle(tmp_path / "raw" / "kaggle")
    figshare = _write_figshare(tmp_path / "raw" / "figshare")
    out = tmp_path / "benchmarks" / "cafa6"
    metadata = prepare_cafa6.build_benchmark(kaggle, figshare, out)
    return out, metadata


def _annotations(path: Path) -> set:
    df = pd.read_csv(path, sep="\t", dtype=str)
    return set(df[["EntryID", "term", "aspect"]].itertuples(index=False, name=None))


def test_writes_standard_split_layout(converted):
    out, metadata = converted

    for part in ("train", "val", "test", "test_NK", "test_LK", "test_PK"):
        for suffix in (".txt", "_annotations.tsv", "_sequences.fasta"):
            assert (out / f"{part}{suffix}").exists(), f"{part}{suffix}"
    assert _annotations(out / "test_annotations.tsv") == {
        ("N00001", "GO:0003824", "MFO"),
        ("L00002", "GO:0008150", "BPO"),
        ("L00002", "GO:0005737", "CCO"),
        ("P00003", "GO:0005737", "CCO"),
    }
    assert _annotations(out / "test_LK_annotations.tsv") == {("L00002", "GO:0008150", "BPO")}
    assert _annotations(out / "test_PK_annotations.tsv") == {
        ("L00002", "GO:0005737", "CCO"),
        ("P00003", "GO:0005737", "CCO"),
    }
    assert _annotations(out / "test_PK_known_annotations.tsv") == {
        ("P00003", "GO:0005575", "CCO"),
        ("L00002", "GO:0005575", "CCO"),
    }
    assert metadata["counts"]["test_subsets"]["PK"] == {"proteins": 2, "MFO": 0, "BPO": 0, "CCO": 2}
    assert metadata["counts"]["train_proteins"] == 2


def test_manifest_and_term_files(converted):
    out, _ = converted

    manifest = TestSubsetManifest.from_csv(out / "test.csv")
    assert manifest.subset_members == {
        "LK": {"L00002"},
        "NK": {"N00001"},
        "PK": {"L00002", "P00003"},
    }
    assert (out / "terms_of_interest.txt").read_text().split() == ["GO:0003674", "GO:0003824", "GO:0008150", "GO:0005575"]
    # non-obsolete graph terms outside the terms of interest
    assert (out / "excluded_terms.txt").read_text().split() == ["GO:0005737"]
    assert (out / "superset.txt").read_text().split() == ["P00001", "N00001", "L00002", "P00003", "X00004"]
    assert (out / "superset_sequences.fasta").read_text().startswith(">P00001\nMKTRAIN\n>N00001\nMKNOKNOW\n")
    assert (out / "IA.tsv").read_text() == "GO:0003674\t0.0\nGO:0003824\t1.5\n"


def test_loads_with_standard_split_loader(converted):
    out, _ = converted

    mgr = ProteinDatasetManager(source=out, transform_labels=False, download_if_missing=False)
    mgr.ensure_ready()

    assert mgr.dataset.metadata["source_format"] == "split_proteins"
    by_split = {}
    for record in mgr.dataset.records.values():
        by_split.setdefault(record.metadata["split"], set()).add(record.uid)
    assert by_split == {"train": {"P00001", "P00003"}, "test": {"N00001", "L00002", "P00003"}}


def test_test_protein_outside_superset_is_rejected(tmp_path):
    kaggle = _write_kaggle(tmp_path / "kaggle")
    figshare = _write_figshare(tmp_path / "figshare")
    (figshare / "May2026_groundtruth_NK.tsv").write_text(HEADER + "Z99999\tGO:0003824\tF\n")

    with pytest.raises(ValueError, match="not in the test superset"):
        prepare_cafa6.build_benchmark(kaggle, figshare, tmp_path / "out")


def test_unpack_kaggle_zip_with_top_level_folder(tmp_path):
    source = _write_kaggle(tmp_path / "src" / "cafa-6-protein-function-prediction")
    archive = tmp_path / "kaggle.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(source.parent))
        zf.writestr("__MACOSX/._junk", "x")

    dest = prepare_cafa6.unpack_kaggle(archive, tmp_path / "raw" / "kaggle")

    assert (dest / "Train" / "train_terms.tsv").exists()
    assert (dest / "Test" / "testsuperset.fasta").exists()
    assert not (dest / "__MACOSX").exists()


def test_fetch_figshare_checks_md5(tmp_path, monkeypatch):
    payload = b"EntryID\tterm\taspect\n"
    monkeypatch.setattr(
        prepare_cafa6,
        "FIGSHARE_FILES",
        {"May2026_groundtruth_NK.tsv": (1, hashlib.md5(payload).hexdigest())},
    )

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield self.data

    calls = []

    def fake_get(url, stream, timeout):
        calls.append(url)
        return FakeResponse(payload if len(calls) == 1 else b"corrupt")

    monkeypatch.setattr(prepare_cafa6.requests, "get", fake_get)

    dest = prepare_cafa6.fetch_figshare(tmp_path / "figshare")
    assert (dest / "May2026_groundtruth_NK.tsv").read_bytes() == payload
    prepare_cafa6.fetch_figshare(tmp_path / "figshare")
    assert len(calls) == 1, "a file with the right checksum is not downloaded again"

    (dest / "May2026_groundtruth_NK.tsv").write_bytes(b"stale")
    with pytest.raises(IOError, match="Checksum mismatch"):
        prepare_cafa6.fetch_figshare(tmp_path / "figshare")
    assert (dest / "May2026_groundtruth_NK.tsv").read_bytes() == b"stale"
