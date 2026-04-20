from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import List, Sequence

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
SPLIT_FILE_SUFFIXES = (".txt", "_annotations.tsv", "_sequences.fasta")
def required_split_filenames() -> List[str]:
    return [f"{split}{suffix}" for split in ("train", "test") for suffix in SPLIT_FILE_SUFFIXES]


def optional_split_filenames(split: str) -> List[str]:
    return [f"{split}{suffix}" for suffix in SPLIT_FILE_SUFFIXES]


def collect_release_files(
    dataset_dir: Path,
    *,
    include_test_csv: bool = True,
    require_test_csv: bool = False,
) -> List[Path]:
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    selected_files: List[Path] = []
    missing_required: List[str] = []
    for filename in required_split_filenames():
        file_path = dataset_dir / filename
        if file_path.is_file():
            selected_files.append(file_path)
        else:
            missing_required.append(filename)

    if missing_required:
        raise FileNotFoundError(
            "Dataset directory is missing required split files: "
            + ", ".join(missing_required)
        )

    for split in ("val",):
        optional_paths = [dataset_dir / filename for filename in optional_split_filenames(split)]
        present = [path for path in optional_paths if path.is_file()]
        if present and len(present) != len(optional_paths):
            raise FileNotFoundError(
                f"Dataset directory has an incomplete optional '{split}' split. "
                f"Expected all of: {', '.join(path.name for path in optional_paths)}"
            )
        selected_files.extend(present)

    test_csv_path = dataset_dir / "test.csv"
    if include_test_csv:
        if test_csv_path.is_file():
            selected_files.append(test_csv_path)
        elif require_test_csv:
            raise FileNotFoundError(f"Dataset directory is missing required optional file: {test_csv_path}")

    # Include any root-level ontology files when present.
    selected_files.extend(sorted(path for path in dataset_dir.glob("*.obo") if path.is_file()))

    return selected_files


def create_split_dataset_archive(
    dataset_dir: Path,
    output_zip: Path,
    *,
    archive_root: str | None = None,
    include_test_csv: bool = True,
    require_test_csv: bool = False,
) -> Path:
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    output_zip = Path(output_zip).expanduser().resolve()
    archive_prefix = archive_root if archive_root is not None else dataset_dir.name
    release_files = collect_release_files(
        dataset_dir,
        include_test_csv=include_test_csv,
        require_test_csv=require_test_csv,
    )

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    compression = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(output_zip, "w", compression=compression) as archive:
        for file_path in release_files:
            relative_name = Path(archive_prefix) / file_path.name if archive_prefix else Path(file_path.name)
            archive.write(file_path, arcname=relative_name.as_posix())

    logger.info(
        "Created dataset release archive=%s files=%s",
        output_zip,
        ",".join(path.name for path in release_files),
    )
    return output_zip


def upload_archive_to_github_release(
    archive_path: Path,
    *,
    repo: str,
    tag: str,
    clobber: bool = True,
) -> None:
    gh_path = shutil.which("gh")
    if gh_path is None:
        raise RuntimeError("GitHub CLI 'gh' is not available on PATH.")

    command = [
        gh_path,
        "release",
        "upload",
        tag,
        str(Path(archive_path).expanduser().resolve()),
        "--repo",
        repo,
    ]
    if clobber:
        command.append("--clobber")

    logger.info("Uploading archive to GitHub release repo=%s tag=%s archive=%s", repo, tag, archive_path)
    subprocess.run(command, check=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Package a split-style ProFuSE dataset directory into a release zip. "
            "The archive includes only train/val/test split files and optionally test.csv."
        )
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Split-style dataset directory containing train/val/test files.",
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        help="Output zip path. Defaults to <dataset_dir.parent>/<dataset_dir.name>.zip.",
    )
    parser.add_argument(
        "--archive-root",
        type=str,
        help="Top-level directory name inside the zip. Defaults to the dataset directory name.",
    )
    parser.add_argument(
        "--exclude-test-csv",
        action="store_true",
        help="Do not include test.csv even if it exists.",
    )
    parser.add_argument(
        "--require-test-csv",
        action="store_true",
        help="Fail if test.csv is missing.",
    )
    parser.add_argument(
        "--release-repo",
        type=str,
        help="Optional GitHub repository in owner/name form for gh release upload.",
    )
    parser.add_argument(
        "--release-tag",
        type=str,
        help="Optional GitHub release tag for gh release upload.",
    )
    parser.add_argument(
        "--no-clobber",
        action="store_true",
        help="Do not pass --clobber to gh release upload.",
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

    output_zip = (
        args.output_zip
        if args.output_zip is not None
        else args.dataset_dir.expanduser().resolve().parent / f"{args.dataset_dir.name}.zip"
    )
    archive_path = create_split_dataset_archive(
        args.dataset_dir,
        output_zip,
        archive_root=args.archive_root,
        include_test_csv=not args.exclude_test_csv,
        require_test_csv=args.require_test_csv,
    )

    if args.release_repo or args.release_tag:
        if not args.release_repo or not args.release_tag:
            parser.error("--release-repo and --release-tag must be provided together.")
        upload_archive_to_github_release(
            archive_path,
            repo=args.release_repo,
            tag=args.release_tag,
            clobber=not args.no_clobber,
        )

    return 0


if __name__ == "__main__":
    raise main()
