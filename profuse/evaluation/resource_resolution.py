from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence


logger = logging.getLogger(__name__)


def bundled_ia_candidates(root: Path) -> list[Path]:
    """Return standard bundled IA candidate paths under a dataset root."""
    return [root / "IA.txt", root / "IA.tsv", root / "IA_computed.txt"]


def load_dataset_for_ia(
    *,
    dataset_ref: Path | str,
    go_obo_path: Path,
    download_if_missing: bool = False,
):
    """Load a dataset through ProteinDatasetManager for IA resolution/computation."""
    from profuse.data.dataset_manager import ProteinDatasetManager

    ref_path = Path(dataset_ref).expanduser()
    mgr_kwargs = {
        "transform_labels": False,
        "go_obo_path": str(go_obo_path),
        "download_if_missing": download_if_missing,
    }
    if ref_path.exists():
        mgr_kwargs["source"] = str(ref_path)
    else:
        mgr_kwargs["dataset_name"] = str(dataset_ref)
    mgr = ProteinDatasetManager(**mgr_kwargs)
    mgr.ensure_ready()
    return mgr


def compute_ia_from_dataset_records(
    *,
    records: Iterable,
    go_obo_path: Path,
    valid_rel: Sequence[str],
    allow_orphans: bool,
    output_path: Path,
) -> Path:
    """Compute IA from already loaded ProteinRecord objects and persist it."""
    from profuse.data.dataset import ProteinDataset
    from profuse.data.goontology import GOOntology, IACalculator

    dataset = ProteinDataset(records={record.uid: record for record in records})
    ontology = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
        obo_file=go_obo_path
    )
    calculator = IACalculator(ontology=ontology)
    ia_map = calculator.compute_ia(dataset, propagate=True)
    calculator.save_ia_file(ia_map, output_path)
    logger.info("Computed IA for %d terms -> %s", len(ia_map), output_path)
    return output_path


def annotation_dataset_from_file(
    annotation_file: Path,
    go_obo_path: Path,
    valid_rel: Sequence[str],
    allow_orphans: bool,
):
    """Build a minimal ProteinDataset from a GT annotation file for IA fallback."""
    from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord
    from profuse.data.goontology import GOOntology

    ontology = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
        obo_file=go_obo_path
    )

    records: Dict[str, ProteinRecord] = {}
    skipped_rows = 0
    with annotation_file.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",") if "," in line else line.split()
            if len(parts) < 2:
                skipped_rows += 1
                continue

            pid, term_in = parts[0], parts[1]
            if not pid or not term_in.startswith("GO:"):
                skipped_rows += 1
                continue

            primary = ontology.primary_id(term_in)
            aspect = ontology.aspect_of(primary)
            if aspect is None:
                skipped_rows += 1
                continue

            record = records.setdefault(pid, ProteinRecord(uid=pid))
            record.go_annotations.append(GOAnnotation(term_id=primary, aspect=aspect))

    if skipped_rows:
        logger.info(
            "Skipped %d non-annotation rows while building IA fallback dataset from %s",
            skipped_rows,
            annotation_file,
        )

    return ProteinDataset(records=records)


def resolve_evaluation_ia_file(
    *,
    ground_truth: str,
    go_obo_path: Path,
    ia_file: Optional[str],
    valid_rel: Sequence[str],
    allow_orphans: bool,
    output_root: Path,
    bundled_ia_candidates_fn: Optional[Callable[[Path], list[Path]]] = None,
    load_dataset_for_ia_fn: Optional[Callable[..., object]] = None,
    annotation_dataset_from_file_fn: Optional[Callable[..., object]] = None,
    compute_ia_from_dataset_records_fn: Optional[Callable[..., Path]] = None,
) -> Optional[Path]:
    """
    Resolve IA for `profuse evaluate`.

    Preference order:
    1) explicit `--ia-file`
    2) bundled `IA.txt` or `IA_computed.txt` beside the GT source
    3) compute IA and persist `IA_computed.txt` under the evaluation output root
    """
    bundled_ia_candidates_fn = bundled_ia_candidates_fn or bundled_ia_candidates
    load_dataset_for_ia_fn = load_dataset_for_ia_fn or load_dataset_for_ia
    annotation_dataset_from_file_fn = (
        annotation_dataset_from_file_fn or annotation_dataset_from_file
    )
    compute_ia_from_dataset_records_fn = (
        compute_ia_from_dataset_records_fn or compute_ia_from_dataset_records
    )

    if ia_file:
        resolved = Path(ia_file).expanduser()
        logger.info("Using explicit IA file: %s", resolved)
        return resolved

    gt_path = Path(ground_truth).expanduser()
    if gt_path.exists():
        search_root = gt_path if gt_path.is_dir() else gt_path.parent
        bundled = next((candidate for candidate in bundled_ia_candidates_fn(search_root) if candidate.exists()), None)
        if bundled is not None:
            logger.info("Using bundled IA file discovered beside ground truth: %s", bundled)
            return bundled

    output_root.mkdir(parents=True, exist_ok=True)
    computed_ia_path = output_root / "IA_computed.txt"

    try:
        if gt_path.suffix.lower() in {".tsv", ".csv"}:
            logger.warning(
                "No IA file provided for annotation-file evaluation. Computing IA from %s directly; "
                "for benchmark-style weighted metrics, prefer an IA file computed from training annotations.",
                gt_path,
            )
            dataset = annotation_dataset_from_file_fn(
                annotation_file=gt_path,
                go_obo_path=go_obo_path,
                valid_rel=valid_rel,
                allow_orphans=allow_orphans,
            )
            if not dataset.records:
                raise ValueError(f"No valid GO annotations found in {gt_path}")
            return compute_ia_from_dataset_records_fn(
                records=dataset.records.values(),
                go_obo_path=go_obo_path,
                valid_rel=valid_rel,
                allow_orphans=allow_orphans,
                output_path=computed_ia_path,
            )

        mgr = load_dataset_for_ia_fn(dataset_ref=gt_path, go_obo_path=go_obo_path, download_if_missing=False)
        train_records = mgr.get_split_records("train")
        if train_records:
            logger.info(
                "No IA file provided; computing IA from train split exposed by ground truth dataset (%d records)",
                len(train_records),
            )
            records = train_records
        else:
            logger.warning(
                "Ground truth dataset %s does not expose a train split. Computing IA from all loaded records instead.",
                gt_path,
            )
            records = list(mgr.dataset.records.values())
        if not records:
            raise ValueError(f"No records available to compute IA from {gt_path}")
        return compute_ia_from_dataset_records_fn(
            records=records,
            go_obo_path=go_obo_path,
            valid_rel=valid_rel,
            allow_orphans=allow_orphans,
            output_path=computed_ia_path,
        )
    except Exception as exc:
        logger.warning("IA fallback computation failed for %s: %s", ground_truth, exc)
        logger.warning("Continuing without IA; weighted metrics will be skipped.")
        return None
