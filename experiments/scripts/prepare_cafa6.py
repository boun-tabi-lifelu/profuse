"""Convert the official CAFA6 release into a standard profuse split benchmark.

Inputs (kept unchanged under ``<data>/raw/cafa6/``):

- ``kaggle/``: the Kaggle competition data (``Train/``, ``Test/testsuperset.fasta``,
  ``go-basic.obo``, ``IA.tsv``, ...). Download it with
  ``kaggle competitions download -c cafa-6-protein-function-prediction`` and pass
  the zip with ``--kaggle``.
- ``figshare/``: the organizers' final-evaluation data (May 2026 ground truth),
  DOI 10.6084/m9.figshare.32861969. Downloaded and MD5-checked by this script.

Output (``<data>/benchmarks/cafa6/``), the same layout ``create-split`` writes
(see ``SplitArtifactWriter``), so the benchmark loads with the standard
``split_proteins`` loader:

- ``train*``: Kaggle training proteins, sequences and annotations
- ``val*``: empty; CAFA6 has no official validation set
- ``test*``: proteins in the May 2026 ground truth (NK + LK + PK)
- ``test_NK*``, ``test_LK*``, ``test_PK*`` and ``test.csv``: the three
  evaluation settings as test subsets
- ``test_PK_known_annotations.tsv``: annotations already public at the
  submission deadline, which the organizers exclude when scoring PK
- ``go-basic.obo``, ``IA.tsv``: the organizers' scoring graph and IA weights
- ``terms_of_interest.txt`` and ``excluded_terms.txt``: the terms the organizers
  score, and the remaining terms of the graph for ``--exclude-terms``
- ``superset.txt``, ``superset_sequences.fasta``: IDs and sequences of the Kaggle test
  superset (prediction targets); also the protein set of ``profuse-cafa6``
- ``metadata.json``: sources, versions, checksums and counts

Usage::

    python experiments/scripts/prepare_cafa6.py --kaggle cafa-6-protein-function-prediction.zip
    python experiments/scripts/prepare_cafa6.py --package dist/   # also zip benchmark + raw files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
import requests

from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord
from profuse.data.io.cafa import load_cafa_fasta, load_cafa_files, write_cafa5
from profuse.data.split import SplitArtifactWriter, SplitResult, SplitSaveOptions, SplitType
from profuse.data.utils import get_data_root

logger = logging.getLogger("prepare_cafa6")

FIGSHARE_DOI = "10.6084/m9.figshare.32861969"
FIGSHARE_URL = "https://ndownloader.figshare.com/files/{file_id}"
# name -> (figshare file id, md5)
FIGSHARE_FILES: Dict[str, Tuple[int, str]] = {
    "README.md": (66194234, "d0bea65f55e9f39a1defe78f904765f4"),
    "go-basic.obo": (66194237, "54799f704d1dd94882f4ac18ff3cdb7c"),
    "IA.tsv": (66194243, "368d7288f0d99dfe6aee594a7bc9d9a6"),
    "May2026_groundtruth_NK.tsv": (66194255, "8bb4e48c6afcb457bfece13a5b5f9d88"),
    "May2026_groundtruth_LK.tsv": (66194258, "a8acf3765083760fdd5d6681cd60dd15"),
    "May2026_groundtruth_PK.tsv": (66194252, "10afc938b08dd62f6b759ec3ccc01c4d"),
    "May2026_groundtruth_PK_known.tsv": (66194240, "96deb2067c580e13420c045a6ea1439f"),
    "May2026_groundtruth_terms_of_interest.txt": (66194246, "84ff532f40e85e719f30af68caa89763"),
    "test_sequences.fasta": (66194249, "20964bca88cd2d39bc5803a352b25c67"),
}
SETTINGS = ("NK", "LK", "PK")
# Aspect letters used in the CAFA6 files.
ASPECTS = {"F": "MFO", "P": "BPO", "C": "CCO"}
KAGGLE_REQUIRED = (
    "Train/train_sequences.fasta",
    "Train/train_terms.tsv",
    "Train/train_taxonomy.tsv",
    "Test/testsuperset.fasta",
)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_figshare(dest: Path, names: Optional[Iterable[str]] = None) -> Path:
    """Download the organizers' evaluation files into ``dest``, checking MD5s."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in names or FIGSHARE_FILES:
        file_id, expected = FIGSHARE_FILES[name]
        path = dest / name
        if path.exists() and md5sum(path) == expected:
            continue
        logger.info("Downloading %s from figshare", name)
        tmp = path.with_suffix(path.suffix + ".part")
        with requests.get(FIGSHARE_URL.format(file_id=file_id), stream=True, timeout=60) as response:
            response.raise_for_status()
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 18):
                    handle.write(chunk)
        actual = md5sum(tmp)
        if actual != expected:
            tmp.unlink(missing_ok=True)
            raise IOError(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        tmp.replace(path)
    return dest


def _find_kaggle_root(directory: Path) -> Path:
    for candidate in [directory, *sorted(p for p in directory.rglob("Train") if p.is_dir())]:
        root = candidate if candidate == directory else candidate.parent
        if all((root / rel).exists() for rel in KAGGLE_REQUIRED):
            return root
    raise FileNotFoundError(f"No CAFA6 Kaggle data (Train/, Test/) found under {directory}")


def unpack_kaggle(source: Path, dest: Path) -> Path:
    """Copy the Kaggle data (a zip or a directory) into ``dest`` with its original layout."""
    if dest.exists() and all((dest / rel).exists() for rel in KAGGLE_REQUIRED):
        return dest
    with tempfile.TemporaryDirectory() as tmp:
        if source.is_file():
            with zipfile.ZipFile(source) as archive:
                members = [m for m in archive.namelist() if not m.startswith("__MACOSX/") and not m.endswith(".DS_Store")]
                archive.extractall(tmp, members=members)
            root = _find_kaggle_root(Path(tmp))
        else:
            root = _find_kaggle_root(source)
        dest.mkdir(parents=True, exist_ok=True)
        for item in root.iterdir():
            target = dest / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
    return dest


def read_annotations(path: Path) -> Dict[str, List[GOAnnotation]]:
    """Read an ``EntryID / term / aspect`` file with CAFA6 aspect letters."""
    frame = pd.read_csv(path, sep="\t", dtype=str)
    missing = {"EntryID", "term", "aspect"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    annotations: Dict[str, List[GOAnnotation]] = defaultdict(list)
    seen: Set[Tuple[str, str, str]] = set()
    for uid, term, letter in frame[["EntryID", "term", "aspect"]].itertuples(index=False):
        aspect = ASPECTS.get(letter)
        if aspect is None:
            raise ValueError(f"{path}: unknown aspect {letter!r} for {uid} {term}")
        if (uid, term, aspect) not in seen:
            seen.add((uid, term, aspect))
            annotations[uid].append(GOAnnotation(term_id=term, aspect=aspect))
    return annotations


def _test_dataset(
    annotations: Dict[str, List[GOAnnotation]],
    superset: ProteinDataset,
    subset: str,
) -> ProteinDataset:
    missing = sorted(uid for uid in annotations if uid not in superset.records)
    if missing:
        raise ValueError(f"{len(missing)} {subset} proteins are not in the test superset, e.g. {missing[:5]}")
    records = {}
    for uid, annots in annotations.items():
        source = superset.records[uid]
        records[uid] = ProteinRecord(
            uid=uid,
            sequence=source.sequence,
            go_annotations=list(annots),
            taxon_id=source.taxon_id,
            metadata={"split": "test", "cafa_version": "6"},
        )
    return ProteinDataset(records=records, metadata={"name": f"cafa6_test_{subset}"})


def obo_terms(path: Path) -> List[str]:
    """Non-obsolete term IDs of an OBO file (alt_ids excluded)."""
    terms: List[str] = []
    term, obsolete, in_term = None, False, False
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("["):
                if in_term and term and not obsolete:
                    terms.append(term)
                in_term, term, obsolete = line == "[Term]", None, False
            elif in_term and line.startswith("id: "):
                term = line[4:]
            elif in_term and line == "is_obsolete: true":
                obsolete = True
    if in_term and term and not obsolete:
        terms.append(term)
    return terms


def build_benchmark(kaggle_dir: Path, figshare_dir: Path, output_dir: Path) -> dict:
    """Write the standard split benchmark and return its metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train = load_cafa_files(
        kaggle_dir / "Train" / "train_sequences.fasta",
        kaggle_dir / "Train" / "train_terms.tsv",
        kaggle_dir / "Train" / "train_taxonomy.tsv",
        version="6",
        split="train",
    )
    train.filter_by_protein_ids([uid for uid, r in train.records.items() if r.go_annotations], inplace=True)
    superset = load_cafa_fasta(kaggle_dir / "Test" / "testsuperset.fasta", version="6")

    subsets = {
        setting: _test_dataset(
            read_annotations(figshare_dir / f"May2026_groundtruth_{setting}.tsv"), superset, setting
        )
        for setting in SETTINGS
    }
    union: Dict[str, List[GOAnnotation]] = defaultdict(list)
    for setting in SETTINGS:
        for uid, record in subsets[setting].records.items():
            have = {(a.term_id, a.aspect) for a in union[uid]}
            union[uid].extend(a for a in record.go_annotations if (a.term_id, a.aspect) not in have)
    test = _test_dataset(union, superset, "all")
    val = ProteinDataset(records={}, metadata={"name": "cafa6_val"})

    SplitArtifactWriter.save(
        SplitResult(train=train, val=val, test=test, test_subsets=subsets, split_type=SplitType.TEMPORAL),
        SplitSaveOptions(
            output_path=output_dir,
            protein_ids=True,
            annotations=True,
            sequences=True,
            annotation_format="cafa5",
        ),
    )

    known = read_annotations(figshare_dir / "May2026_groundtruth_PK_known.tsv")
    write_cafa5(
        ProteinDataset(records={uid: ProteinRecord(uid=uid, go_annotations=a) for uid, a in known.items()}),
        str(output_dir / "test_PK_known_annotations.tsv"),
    )

    shutil.copy2(figshare_dir / "go-basic.obo", output_dir / "go-basic.obo")
    shutil.copy2(figshare_dir / "IA.tsv", output_dir / "IA.tsv")
    toi = [
        line.strip()
        for line in (figshare_dir / "May2026_groundtruth_terms_of_interest.txt").read_text().splitlines()
        if line.strip().startswith("GO:")
    ]
    toi_set = set(toi)
    excluded = [t for t in obo_terms(output_dir / "go-basic.obo") if t not in toi_set]
    (output_dir / "terms_of_interest.txt").write_text("".join(f"{t}\n" for t in toi))
    (output_dir / "excluded_terms.txt").write_text("".join(f"{t}\n" for t in excluded))
    (output_dir / "superset.txt").write_text("".join(f"{uid}\n" for uid in superset.records))
    # sequence source for the profuse-cafa6 snapshots (create-dataset --seq-sources <this file>)
    with open(output_dir / "superset_sequences.fasta", "w") as handle:
        for uid, record in superset.records.items():
            seq = record.sequence or ""
            handle.write(f">{uid}\n" + "".join(f"{seq[i:i + 60]}\n" for i in range(0, len(seq), 60)))

    def _aspect_counts(ds: ProteinDataset) -> Dict[str, int]:
        return {
            aspect: sum(1 for r in ds.records.values() if any(a.aspect == aspect for a in r.go_annotations))
            for aspect in ("MFO", "BPO", "CCO")
        }

    metadata = {
        "name": "cafa6",
        "description": "Official CAFA6 data in profuse split format: Kaggle training set and May 2026 ground truth",
        "sources": {
            "kaggle": {
                "competition": "cafa-6-protein-function-prediction",
                "training_annotations": "UniProtKB/Swiss-Prot release 2025_03 (2025-06-18)",
                "go_release": "2025-06-01",
                "files": {rel: md5sum(kaggle_dir / rel) for rel in KAGGLE_REQUIRED},
            },
            "figshare": {
                "doi": FIGSHARE_DOI,
                "known_cutoff_t0": "UniProt-GOA 2025-12-04 (release 229) + Swiss-Prot 2026_01 (2026-01-28)",
                "ground_truth_t1": "UniProt-GOA 2026-04-30 (release 232)",
                "files": {name: md5sum(figshare_dir / name) for name in FIGSHARE_FILES if (figshare_dir / name).exists()},
            },
        },
        "counts": {
            "train_proteins": len(train.records),
            "superset_proteins": len(superset.records),
            "test_proteins": len(test.records),
            "test_annotations": sum(len(r.go_annotations) for r in test.records.values()),
            "test_subsets": {s: {"proteins": len(d.records), **_aspect_counts(d)} for s, d in subsets.items()},
            "known_proteins": len(known),
            "terms_of_interest": len(toi),
            "excluded_terms": len(excluded),
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def package(directory: Path, archive: Path) -> Path:
    """Zip ``directory`` so that it extracts to a single top-level folder.

    Archives inside it are skipped: the benchmark downloader keeps ``cafa6.zip`` in the folder.
    """
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name != ".DS_Store" and path.suffix != ".zip":
                zf.write(path, Path(directory.name) / path.relative_to(directory))
    return archive


def main(argv: Optional[List[str]] = None) -> None:
    data_root = get_data_root()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kaggle", type=Path, help="Kaggle CAFA6 zip or directory (copied into the raw directory)")
    parser.add_argument("--raw-dir", type=Path, default=data_root / "raw" / "cafa6")
    parser.add_argument("--output", type=Path, default=data_root / "benchmarks" / "cafa6")
    parser.add_argument("--package", type=Path, help="Also write cafa6.zip and cafa6-raw.zip into this directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    kaggle_dir = args.raw_dir / "kaggle"
    if args.kaggle is not None:
        unpack_kaggle(args.kaggle, kaggle_dir)
    if not all((kaggle_dir / rel).exists() for rel in KAGGLE_REQUIRED):
        parser.error(f"Kaggle data missing under {kaggle_dir}; pass --kaggle <zip or directory>")
    figshare_dir = fetch_figshare(args.raw_dir / "figshare")

    metadata = build_benchmark(kaggle_dir, figshare_dir, args.output)
    logger.info("Wrote %s: %s", args.output, json.dumps(metadata["counts"]))

    if args.package is not None:
        for archive in (
            package(args.output, args.package / "cafa6.zip"),
            package(args.raw_dir, args.package / "cafa6-raw.zip"),
        ):
            logger.info("Packaged %s (%.1f MB, md5 %s)", archive, archive.stat().st_size / 1e6, md5sum(archive))


if __name__ == "__main__":
    main()
