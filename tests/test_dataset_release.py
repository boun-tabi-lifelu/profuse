import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from profuse.dataset_release import (
    collect_release_files,
    create_split_dataset_archive,
    upload_archive_to_github_release,
)


def _write_release_fixture(dataset_dir: Path, *, include_test_csv: bool = True) -> None:
    for split in ("train", "val", "test"):
        (dataset_dir / f"{split}.txt").write_text(f"{split}_protein\n", encoding="utf-8")
        (dataset_dir / f"{split}_annotations.tsv").write_text(
            "EntryID\tterm\taspect\n"
            f"{split}_protein\tGO:0000001\tMFO\n",
            encoding="utf-8",
        )
        (dataset_dir / f"{split}_sequences.fasta").write_text(
            f">{split}_protein\nMAAA\n",
            encoding="utf-8",
        )

    if include_test_csv:
        (dataset_dir / "test.csv").write_text(
            "uid,seq_40,seq_hard\n"
            "test_protein,True,True\n",
            encoding="utf-8",
        )

    (dataset_dir / "test_lt_40.txt").write_text("test_protein\n", encoding="utf-8")
    (dataset_dir / "test_seq_hard_sequences.fasta").write_text(">test_protein\nMAAA\n", encoding="utf-8")
    (dataset_dir / "go.obo").write_text("[Term]\nid: GO:0000001\n", encoding="utf-8")


def test_collect_release_files_requires_core_split_files(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_release_fixture(dataset_dir)

    selected = collect_release_files(dataset_dir, include_test_csv=True, require_test_csv=True)

    assert [path.name for path in selected] == [
        "train.txt",
        "train_annotations.tsv",
        "train_sequences.fasta",
        "val.txt",
        "val_annotations.tsv",
        "val_sequences.fasta",
        "test.txt",
        "test_annotations.tsv",
        "test_sequences.fasta",
        "test.csv",
        "go.obo",
    ]


def test_collect_release_files_can_skip_missing_test_csv(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_release_fixture(dataset_dir, include_test_csv=False)

    selected = collect_release_files(dataset_dir, include_test_csv=True, require_test_csv=False)

    assert all(path.name != "test.csv" for path in selected)


def test_collect_release_files_rejects_missing_required_split_file(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_release_fixture(dataset_dir)
    (dataset_dir / "val_sequences.fasta").unlink()

    with pytest.raises(FileNotFoundError, match="val_sequences.fasta"):
        collect_release_files(dataset_dir)


def test_create_split_dataset_archive_only_packages_release_files(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_release_fixture(dataset_dir)
    output_zip = tmp_path / "release.zip"

    archive_path = create_split_dataset_archive(
        dataset_dir,
        output_zip,
        archive_root="cafa3",
        include_test_csv=True,
        require_test_csv=True,
    )

    assert archive_path == output_zip.resolve()
    with zipfile.ZipFile(output_zip, "r") as archive:
        assert sorted(archive.namelist()) == sorted(
            [
                "cafa3/train.txt",
                "cafa3/train_annotations.tsv",
                "cafa3/train_sequences.fasta",
                "cafa3/val.txt",
                "cafa3/val_annotations.tsv",
                "cafa3/val_sequences.fasta",
                "cafa3/test.txt",
                "cafa3/test_annotations.tsv",
                "cafa3/test_sequences.fasta",
                "cafa3/test.csv",
                "cafa3/go.obo",
            ]
        )


def test_upload_archive_to_github_release_uses_gh_release_upload(tmp_path):
    archive_path = tmp_path / "dataset.zip"
    archive_path.write_bytes(b"zip-bytes")

    with patch("profuse.dataset_release.shutil.which", return_value="/usr/bin/gh"), patch(
        "profuse.dataset_release.subprocess.run"
    ) as mock_run:
        upload_archive_to_github_release(
            archive_path,
            repo="boun-tabi-lifelu/profuse-datasets",
            tag="v1.0.0",
            clobber=True,
        )

    mock_run.assert_called_once_with(
        [
            "/usr/bin/gh",
            "release",
            "upload",
            "v1.0.0",
            str(archive_path.resolve()),
            "--repo",
            "boun-tabi-lifelu/profuse-datasets",
            "--clobber",
        ],
        check=True,
    )


def test_upload_archive_to_github_release_requires_gh(tmp_path):
    archive_path = tmp_path / "dataset.zip"
    archive_path.write_bytes(b"zip-bytes")

    with patch("profuse.dataset_release.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="gh"):
            upload_archive_to_github_release(
                archive_path,
                repo="boun-tabi-lifelu/profuse-datasets",
                tag="v1.0.0",
            )
