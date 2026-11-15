"""Tests for the CAFA6 final-evaluation data fetcher (no network)."""

import hashlib
from pathlib import Path

import pytest

from profuse.data.benchmarks import cafa6_eval
from profuse.data.benchmarks.cafa6_eval import (
    CAFA6_EVAL_FILES,
    Cafa6EvalFile,
    cafa6_eval_paths,
    download_cafa6_evaluation,
    write_cafa6_test_terms,
)


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


@pytest.fixture
def fake_files(monkeypatch):
    """Replace the published manifest with tiny stand-ins and stub out HTTP."""
    payloads = {
        "May2026_groundtruth_NK.tsv": b"EntryID\tterm\taspect\nA\tGO:0003674\tF\n",
        "May2026_groundtruth_LK.tsv": b"EntryID\tterm\taspect\nB\tGO:0005575\tC\n",
        "May2026_groundtruth_PK.tsv": b"EntryID\tterm\taspect\nC\tGO:0008150\tP\n",
    }
    manifest = {
        name: Cafa6EvalFile(name, i, _md5(data), len(data))
        for i, (name, data) in enumerate(payloads.items())
    }
    by_url = {spec.url: payloads[name] for name, spec in manifest.items()}
    calls = []

    def fake_download(url, dest, timeout=60):
        calls.append(url)
        Path(dest).write_bytes(by_url[url])

    monkeypatch.setattr(cafa6_eval, "CAFA6_EVAL_FILES", manifest)
    monkeypatch.setattr(cafa6_eval, "_download", fake_download)
    return payloads, calls


def test_manifest_covers_scoring_files():
    names = set(CAFA6_EVAL_FILES)
    for required in (
        "go-basic.obo",
        "IA.tsv",
        "May2026_groundtruth_NK.tsv",
        "May2026_groundtruth_LK.tsv",
        "May2026_groundtruth_PK.tsv",
        "May2026_groundtruth_PK_known.tsv",
        "May2026_groundtruth_terms_of_interest.txt",
    ):
        assert required in names
    assert all(len(spec.md5) == 32 for spec in CAFA6_EVAL_FILES.values())


def test_download_writes_into_test_groundtruth_dir_and_is_idempotent(tmp_path, fake_files):
    payloads, calls = fake_files

    paths = download_cafa6_evaluation(tmp_path)

    assert paths.root == tmp_path / "Test" / "groundtruth"
    for name, data in payloads.items():
        assert (paths.root / name).read_bytes() == data
    assert len(calls) == 3

    download_cafa6_evaluation(tmp_path)
    assert len(calls) == 3, "files with matching checksums must not be re-downloaded"


def test_download_replaces_corrupt_file(tmp_path, fake_files):
    payloads, calls = fake_files
    root = cafa6_eval_paths(tmp_path).root
    root.mkdir(parents=True)
    (root / "May2026_groundtruth_PK.tsv").write_bytes(b"truncated")

    download_cafa6_evaluation(tmp_path)

    assert (root / "May2026_groundtruth_PK.tsv").read_bytes() == payloads["May2026_groundtruth_PK.tsv"]
    assert len(calls) == 3


def test_checksum_mismatch_raises_and_removes_file(tmp_path, monkeypatch, fake_files):
    monkeypatch.setattr(cafa6_eval, "_download", lambda url, dest, timeout=60: Path(dest).write_bytes(b"bad"))

    with pytest.raises(IOError, match="Checksum mismatch"):
        download_cafa6_evaluation(tmp_path, files=["May2026_groundtruth_NK.tsv"])
    assert not (tmp_path / "Test" / "groundtruth" / "May2026_groundtruth_NK.tsv").exists()


def test_unknown_file_and_setting_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown CAFA6 evaluation files"):
        download_cafa6_evaluation(tmp_path, files=["nope.tsv"])
    with pytest.raises(ValueError, match="Unknown CAFA6 setting"):
        cafa6_eval_paths(tmp_path).ground_truth("XX")


def test_write_test_terms_unions_settings_and_dedupes(tmp_path, fake_files):
    download_cafa6_evaluation(tmp_path)
    pk = cafa6_eval_paths(tmp_path).ground_truth("PK")
    pk.write_text(pk.read_text() + "C\tGO:0008150\tP\nA\tGO:0003674\tF\n")

    dest = write_cafa6_test_terms(tmp_path)

    assert dest == tmp_path / "Test" / "test_terms.tsv"
    assert dest.read_text().splitlines() == [
        "EntryID\tterm\taspect",
        "A\tGO:0003674\tF",
        "B\tGO:0005575\tC",
        "C\tGO:0008150\tP",
    ]


def test_write_test_terms_requires_ground_truth(tmp_path):
    with pytest.raises(FileNotFoundError, match="CAFA6 ground truth missing"):
        write_cafa6_test_terms(tmp_path)


@pytest.mark.parametrize(("name", "expect_fetch"), [("cafa6", True), ("cafa5", False)])
def test_benchmark_downloader_fetches_cafa6_ground_truth(tmp_path, monkeypatch, name, expect_fetch):
    from profuse.data.benchmarks.downloader import BenchmarkDownloader

    calls = []
    monkeypatch.setattr(BenchmarkDownloader, "_download_and_extract", lambda self, n, c: self.output_dir)
    monkeypatch.setattr(cafa6_eval, "download_cafa6_evaluation", lambda root: calls.append(("download", Path(root))))
    monkeypatch.setattr(cafa6_eval, "write_cafa6_test_terms", lambda root: calls.append(("write", Path(root))))

    BenchmarkDownloader(tmp_path).download(name)

    assert calls == ([("download", tmp_path), ("write", tmp_path)] if expect_fetch else [])
