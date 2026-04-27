from pathlib import Path
from unittest.mock import patch

from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord
from profuse.export_split_dataset import _collect_export_files, export_split_dataset


def _record(uid: str, split: str, *, annotated: bool = True) -> ProteinRecord:
    record = ProteinRecord(uid=uid, sequence="MAAA")
    if annotated:
        record.go_annotations = [GOAnnotation(term_id="GO:0000001", aspect="MFO")]
    record.metadata["split"] = split
    return record


def test_export_split_dataset_writes_parquet_for_unsplit_dataset(tmp_path: Path):
    dataset = ProteinDataset()
    record = ProteinRecord(uid="P1", sequence="MAAA")
    record.go_annotations = [GOAnnotation(term_id="GO:0000001", aspect="MFO")]
    dataset.add_record(record)

    output_dir = tmp_path / "exported"
    with patch("profuse.export_split_dataset._load_dataset_with_manager", return_value=dataset):
        export_split_dataset(
            dataset_ref=tmp_path / "source",
            output_dir=output_dir,
            copy_obo_files=False,
        )

    assert (output_dir / "dataset.parquet").exists()
    assert not (output_dir / "train.txt").exists()
    assert not (output_dir / "test.txt").exists()


def test_collect_export_files_includes_unsplit_parquet(tmp_path: Path):
    output_dir = tmp_path / "exported"
    output_dir.mkdir()
    parquet_path = output_dir / "dataset.parquet"
    parquet_path.write_bytes(b"fake parquet")

    assert _collect_export_files(output_dir) == [parquet_path]


def test_export_split_dataset_skips_missing_val_split(tmp_path: Path):
    dataset = ProteinDataset()
    dataset.add_record(_record("TRAIN1", "train"))
    dataset.add_record(_record("TEST1", "test"))

    output_dir = tmp_path / "exported"
    with patch("profuse.export_split_dataset._load_dataset_with_manager", return_value=dataset):
        export_split_dataset(
            dataset_ref=tmp_path / "source",
            output_dir=output_dir,
            copy_obo_files=False,
        )

    assert (output_dir / "train.txt").exists()
    assert (output_dir / "train_annotations.tsv").exists()
    assert (output_dir / "train_sequences.fasta").exists()
    assert not (output_dir / "val.txt").exists()
    assert not (output_dir / "val_annotations.tsv").exists()
    assert not (output_dir / "val_sequences.fasta").exists()
    assert (output_dir / "test.txt").exists()
    assert (output_dir / "test_annotations.tsv").exists()
    assert (output_dir / "test_sequences.fasta").exists()


def test_export_split_dataset_skips_unlabeled_val_split(tmp_path: Path):
    dataset = ProteinDataset()
    dataset.add_record(_record("TRAIN1", "train"))
    dataset.add_record(_record("VAL1", "val", annotated=False))
    dataset.add_record(_record("TEST1", "test"))

    output_dir = tmp_path / "exported"
    with patch("profuse.export_split_dataset._load_dataset_with_manager", return_value=dataset):
        export_split_dataset(
            dataset_ref=tmp_path / "source",
            output_dir=output_dir,
            copy_obo_files=False,
        )

    assert not (output_dir / "val.txt").exists()
    assert not (output_dir / "val_annotations.tsv").exists()
    assert not (output_dir / "val_sequences.fasta").exists()
