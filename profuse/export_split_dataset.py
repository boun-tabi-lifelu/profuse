from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import Sequence

from profuse.data.dataset import ProteinDataset
from profuse.data.split import (
    SplitArtifactWriter,
    SplitSaveOptions,
    _load_dataset_with_manager,
)

logger = logging.getLogger(__name__)


def _collect_export_files(output_dir: Path) -> list[Path]:
    patterns = (
        "dataset.parquet",
        "*.txt",
        "*_annotations.tsv",
        "*_sequences.fasta",
        "*.obo",
        "test.csv",
    )
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(output_dir.glob(pattern)):
            if path.is_file() and path not in seen:
                files.append(path)
                seen.add(path)
    return files


def push_export_to_hub(
    *,
    output_dir: Path,
    repo_id: str,
    repo_type: str = "dataset",
    private: bool = False,
    token: str | None = None,
    path_prefix: str = "",
    revision: str | None = None,
) -> list[Path]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face upload requested but `huggingface_hub` is not installed."
        ) from exc

    output_dir = Path(output_dir).expanduser().resolve()
    files = _collect_export_files(output_dir)
    if not files:
        raise ValueError(f"No exported split files found in {output_dir}")

    clean_prefix = path_prefix.strip("/")
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
    )

    for local_path in files:
        relative_path = local_path.relative_to(output_dir).as_posix()
        path_in_repo = f"{clean_prefix}/{relative_path}" if clean_prefix else relative_path
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
        )

    logger.info("Uploaded %d exported files to Hugging Face repo %s", len(files), repo_id)
    return files


def _ids_from_split_metadata(raw_value: object) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, dict):
        if "uids" in raw_value and isinstance(raw_value["uids"], (list, tuple, set)):
            return [str(uid) for uid in raw_value["uids"]]
        return [str(uid) for uid, include in raw_value.items() if include]
    if isinstance(raw_value, (list, tuple, set)):
        return [str(uid) for uid in raw_value]
    return []


def select_split_dataset(dataset: ProteinDataset, split: str) -> ProteinDataset:
    split_dataset = dataset.get_split(split)
    if split_dataset.records:
        return split_dataset

    split_ids = _ids_from_split_metadata((dataset.metadata.get("splits", {}) or {}).get(split))
    if split_ids:
        return dataset.filter_by_protein_ids(split_ids, inplace=False)

    raise ValueError(
        f"Dataset does not expose a non-empty '{split}' split via record metadata or dataset metadata."
    )


def maybe_select_split_dataset(dataset: ProteinDataset, split: str) -> ProteinDataset | None:
    try:
        return select_split_dataset(dataset, split)
    except ValueError:
        return None


def _has_any_annotations(dataset: ProteinDataset) -> bool:
    return any(record.go_annotations for record in dataset.records.values())


def export_unsplit_dataset(dataset: ProteinDataset, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "dataset.parquet"
    dataset.save(dataset_path, fmt="parquet")
    logger.info(
        "Exported unsplit dataset output=%s proteins=%d",
        dataset_path,
        len(dataset.records),
    )
    return dataset_path


def copy_root_obo_files(source_dir: Path, output_dir: Path) -> list[Path]:
    copied: list[Path] = []
    if not source_dir.is_dir():
        return copied

    for obo_path in sorted(source_dir.glob("*.obo")):
        if obo_path.is_file():
            destination = output_dir / obo_path.name
            shutil.copy2(obo_path, destination)
            copied.append(destination)
    return copied


def export_split_dataset(
    *,
    dataset_ref: str | Path,
    output_dir: Path,
    go_obo_path: str | Path | None = None,
    support_threshold: int | None = None,
    annotation_format: str = "cafa5",
    test_subset_manifest: str | Path | None = None,
    test_subset_manifest_name: str = "test.csv",
    copy_obo_files: bool = True,
) -> Path:
    dataset = _load_dataset_with_manager(
        dataset_ref,
        go_obo_path=go_obo_path,
        support_threshold=support_threshold,
        transform_labels=False,
    )

    train_dataset = maybe_select_split_dataset(dataset, "train")
    val_dataset = maybe_select_split_dataset(dataset, "val")
    test_dataset = maybe_select_split_dataset(dataset, "test")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if (train_dataset is None or not train_dataset.records) and (
        test_dataset is None or not test_dataset.records
    ):
        export_unsplit_dataset(dataset, output_dir)
        source_dir = Path(dataset_ref).expanduser()
        if copy_obo_files and source_dir.exists():
            copied_obo = copy_root_obo_files(source_dir, output_dir)
        else:
            copied_obo = []
        logger.info(
            "Exported unsplit dataset source=%s output=%s proteins=%d copied_obo=%s",
            dataset_ref,
            output_dir,
            len(dataset.records),
            ",".join(path.name for path in copied_obo) if copied_obo else "none",
        )
        return output_dir

    if train_dataset is None or not train_dataset.records:
        raise ValueError("Dataset does not expose a non-empty 'train' split.")
    if test_dataset is None or not test_dataset.records:
        raise ValueError("Dataset does not expose a non-empty 'test' split.")

    save_opts = SplitSaveOptions(
        output_path=output_dir,
        protein_ids=True,
        annotations=True,
        sequences=True,
        annotation_format=annotation_format,  # type: ignore[arg-type]
        save_test_subset_manifest=False,
    )
    SplitArtifactWriter.save_part(train_dataset, output_dir, "train", save_opts)
    val_exported = False
    if val_dataset is None or not val_dataset.records:
        logger.info("Skipping val export because the validation split is empty or unavailable.")
    elif not _has_any_annotations(val_dataset):
        logger.info("Skipping val export because the validation split has no GO annotations.")
    else:
        SplitArtifactWriter.save_part(val_dataset, output_dir, "val", save_opts)
        val_exported = True
    SplitArtifactWriter.save_part(test_dataset, output_dir, "test", save_opts)

    if test_subset_manifest is not None:
        manifest_src = Path(test_subset_manifest).expanduser().resolve()
        if not manifest_src.is_file():
            raise FileNotFoundError(f"Test subset manifest not found: {manifest_src}")
        shutil.copy2(manifest_src, output_dir / test_subset_manifest_name)

    source_dir = Path(dataset_ref).expanduser()
    if copy_obo_files and source_dir.exists():
        copied_obo = copy_root_obo_files(source_dir, output_dir)
    else:
        copied_obo = []

    logger.info(
        "Exported split dataset source=%s output=%s train=%d val=%d test=%d copied_obo=%s manifest=%s",
        dataset_ref,
        output_dir,
        len(train_dataset.records),
        len(val_dataset.records) if val_dataset is not None else 0,
        len(test_dataset.records),
        ",".join(path.name for path in copied_obo) if copied_obo else "none",
        test_subset_manifest_name if test_subset_manifest is not None else "none",
    )
    if not val_exported:
        logger.info("Validation split was omitted from release export output=%s", output_dir)
    return output_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a dataset artifact that already contains split metadata into "
            "split-style train/val/test files: *.txt, *_annotations.tsv, *_sequences.fasta."
        )
    )
    parser.add_argument(
        "dataset",
        help="Dataset reference or local dataset directory/file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where split-style files will be written.",
    )
    parser.add_argument(
        "--go-obo",
        type=Path,
        help="Optional GO OBO path forwarded to dataset loading.",
    )
    parser.add_argument(
        "--support-threshold",
        type=int,
        help="Optional support threshold forwarded to dataset loading.",
    )
    parser.add_argument(
        "--annotation-format",
        default="cafa5",
        choices=["cafa5", "pdbch"],
        help="Annotation writer format for *_annotations.tsv files.",
    )
    parser.add_argument(
        "--test-subset-manifest",
        type=Path,
        help="Optional test.csv source to copy into the output directory.",
    )
    parser.add_argument(
        "--test-subset-manifest-name",
        default="test.csv",
        help="Filename for the copied test subset manifest. Default: test.csv",
    )
    parser.add_argument(
        "--no-copy-obo",
        action="store_true",
        help="Do not copy root-level *.obo files from the dataset source directory.",
    )
    parser.add_argument(
        "--hf-repo-id",
        help="Optional Hugging Face Hub repo id. If set, upload exported files directly without zipping.",
    )
    parser.add_argument(
        "--hf-repo-type",
        default="dataset",
        choices=["dataset", "model", "space"],
        help="Hugging Face Hub repo type. Default: dataset.",
    )
    parser.add_argument(
        "--hf-private",
        action="store_true",
        help="Create/use the Hugging Face repo as private.",
    )
    parser.add_argument(
        "--hf-token",
        help="Optional Hugging Face token. If omitted, huggingface_hub uses the logged-in token/environment.",
    )
    parser.add_argument(
        "--hf-path-prefix",
        default="",
        help="Optional directory prefix inside the Hugging Face repo.",
    )
    parser.add_argument(
        "--hf-revision",
        help="Optional branch/revision to upload to.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable INFO-level logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    output_dir = export_split_dataset(
        dataset_ref=args.dataset,
        output_dir=args.output_dir,
        go_obo_path=args.go_obo,
        support_threshold=args.support_threshold,
        annotation_format=args.annotation_format,
        test_subset_manifest=args.test_subset_manifest,
        test_subset_manifest_name=args.test_subset_manifest_name,
        copy_obo_files=not args.no_copy_obo,
    )
    if args.hf_repo_id:
        push_export_to_hub(
            output_dir=output_dir,
            repo_id=args.hf_repo_id,
            repo_type=args.hf_repo_type,
            private=args.hf_private,
            token=args.hf_token,
            path_prefix=args.hf_path_prefix,
            revision=args.hf_revision,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
