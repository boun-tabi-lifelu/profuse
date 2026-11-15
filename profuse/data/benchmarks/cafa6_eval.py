"""CAFA6 final-evaluation data (May 2026 ground truth).

The CAFA6 Kaggle release only ships training data and an unannotated test
superset. The organizers published the final-evaluation files separately on
figshare (DOI 10.6084/m9.figshare.32861969, CC BY 4.0):

- ``go-basic.obo``: frozen GO graph used for scoring (release 2025-06-01)
- ``IA.tsv``: information accretion weights for that graph
- ``May2026_groundtruth_{NK,LK,PK}.tsv``: new experimental annotations gained
  between the submission deadline (t0, 2026-02-02) and the final evaluation
  (t1, 2026-04-30 GOA), split into No/Limited/Partial Knowledge settings
- ``May2026_groundtruth_PK_known.tsv``: annotations already public at t0;
  excluded from Partial Knowledge scoring
- ``May2026_groundtruth_terms_of_interest.txt``: GO terms present in both the
  frozen and the t1 graph; only these are scored
- ``test_sequences.fasta``: test proteins whose sequence did not change

As with the CAFA3 release, the raw files go to ``<cafa6 root>/Test/groundtruth/``
and the union of the NK/LK/PK ground truth is written to
``<cafa6 root>/Test/test_terms.tsv``, which the standard CAFA loader reads as the
test split.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Literal, Optional

import requests

logger = logging.getLogger(__name__)

CAFA6_TEST_DIRNAME = "Test"
CAFA6_EVAL_DIRNAME = "groundtruth"
CAFA6_TEST_TERMS = "test_terms.tsv"
CAFA6_EVAL_DOI = "10.6084/m9.figshare.32861969"
CAFA6_EVAL_ARTICLE_URL = "https://figshare.com/articles/dataset/CAFA6_Kaggle_Evaluation_Data/32861969"
_FIGSHARE_DOWNLOAD = "https://ndownloader.figshare.com/files/{file_id}"

Cafa6Setting = Literal["NK", "LK", "PK"]
CAFA6_SETTINGS: tuple[Cafa6Setting, ...] = ("NK", "LK", "PK")


@dataclass(frozen=True)
class Cafa6EvalFile:
    name: str
    file_id: int
    md5: str
    size: int

    @property
    def url(self) -> str:
        return _FIGSHARE_DOWNLOAD.format(file_id=self.file_id)


CAFA6_EVAL_FILES: Dict[str, Cafa6EvalFile] = {
    f.name: f
    for f in (
        Cafa6EvalFile("README.md", 66194234, "d0bea65f55e9f39a1defe78f904765f4", 5218),
        Cafa6EvalFile("go-basic.obo", 66194237, "54799f704d1dd94882f4ac18ff3cdb7c", 31350074),
        Cafa6EvalFile("IA.tsv", 66194243, "368d7288f0d99dfe6aee594a7bc9d9a6", 992562),
        Cafa6EvalFile("May2026_groundtruth_NK.tsv", 66194255, "8bb4e48c6afcb457bfece13a5b5f9d88", 170932),
        Cafa6EvalFile("May2026_groundtruth_LK.tsv", 66194258, "a8acf3765083760fdd5d6681cd60dd15", 135464),
        Cafa6EvalFile("May2026_groundtruth_PK.tsv", 66194252, "10afc938b08dd62f6b759ec3ccc01c4d", 621932),
        Cafa6EvalFile("May2026_groundtruth_PK_known.tsv", 66194240, "96deb2067c580e13420c045a6ea1439f", 4702868),
        Cafa6EvalFile(
            "May2026_groundtruth_terms_of_interest.txt", 66194246, "84ff532f40e85e719f30af68caa89763", 422091
        ),
        Cafa6EvalFile("test_sequences.fasta", 66194249, "20964bca88cd2d39bc5803a352b25c67", 102911128),
    )
}


@dataclass(frozen=True)
class Cafa6EvalPaths:
    """Resolved locations of the CAFA6 final-evaluation files."""

    root: Path

    def ground_truth(self, setting: Cafa6Setting) -> Path:
        if setting not in CAFA6_SETTINGS:
            raise ValueError(f"Unknown CAFA6 setting '{setting}'. Expected one of {CAFA6_SETTINGS}.")
        return self.root / f"May2026_groundtruth_{setting}.tsv"

    def ground_truth_files(self) -> list[Path]:
        return [self.ground_truth(s) for s in CAFA6_SETTINGS]


def cafa6_eval_paths(dataset_root: Path | str) -> Cafa6EvalPaths:
    return Cafa6EvalPaths(Path(dataset_root) / CAFA6_TEST_DIRNAME / CAFA6_EVAL_DIRNAME)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, timeout: int = 60) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 18):
                    if chunk:
                        handle.write(chunk)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def download_cafa6_evaluation(
    dataset_root: Path | str,
    *,
    files: Optional[Iterable[str]] = None,
    verify: bool = True,
) -> Cafa6EvalPaths:
    """Download the CAFA6 final-evaluation files into ``<dataset_root>/Test/groundtruth``.

    Files that already exist with the expected checksum are skipped, so this is
    safe to call on every benchmark access.

    Args:
        dataset_root: CAFA6 benchmark directory (the one holding ``Train/``).
        files: Optional subset of file names from :data:`CAFA6_EVAL_FILES`.
        verify: Check MD5 checksums against the published values.
    """
    paths = cafa6_eval_paths(dataset_root)
    paths.root.mkdir(parents=True, exist_ok=True)

    selected = list(files) if files is not None else list(CAFA6_EVAL_FILES)
    unknown = [name for name in selected if name not in CAFA6_EVAL_FILES]
    if unknown:
        raise ValueError(f"Unknown CAFA6 evaluation files: {unknown}")

    for name in selected:
        spec = CAFA6_EVAL_FILES[name]
        dest = paths.root / name
        if dest.exists() and (not verify or _md5(dest) == spec.md5):
            logger.debug("CAFA6 evaluation file present: %s", dest)
            continue

        logger.info("Downloading CAFA6 evaluation file %s (%.1f MB)", name, spec.size / 1e6)
        _download(spec.url, dest)
        if verify:
            actual = _md5(dest)
            if actual != spec.md5:
                dest.unlink(missing_ok=True)
                raise IOError(f"Checksum mismatch for {name}: expected {spec.md5}, got {actual}")

    logger.info("CAFA6 evaluation data ready at %s (DOI %s)", paths.root, CAFA6_EVAL_DOI)
    return paths


def write_cafa6_test_terms(dataset_root: Path | str) -> Path:
    """Write ``Test/test_terms.tsv`` as the deduplicated union of the NK/LK/PK ground truth.

    This mirrors CAFA3/CAFA5, whose releases ship ``test_terms.tsv`` next to
    ``testsuperset.fasta``.
    """
    paths = cafa6_eval_paths(dataset_root)
    missing = [p.name for p in paths.ground_truth_files() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"CAFA6 ground truth missing under {paths.root}: {missing}")

    seen: set[tuple[str, str, str]] = set()
    rows: list[str] = []
    for gt_file in paths.ground_truth_files():
        with gt_file.open() as handle:
            header = handle.readline().rstrip("\n").split("\t")
            if header[:3] != ["EntryID", "term", "aspect"]:
                raise ValueError(f"Unexpected header in {gt_file}: {header}")
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 3:
                    continue
                key = (fields[0], fields[1], fields[2])
                if key not in seen:
                    seen.add(key)
                    rows.append("\t".join(key))

    dest = Path(dataset_root) / CAFA6_TEST_DIRNAME / CAFA6_TEST_TERMS
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("EntryID\tterm\taspect\n" + "".join(r + "\n" for r in rows))
    logger.info("Wrote %d CAFA6 test annotations to %s", len(rows), dest)
    return dest
