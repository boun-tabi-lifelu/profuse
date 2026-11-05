#!/usr/bin/env python3
"""
Run MMseqs2/Foldseek scoring sweeps and fit a validation-trained meta ensemble.

For each aspect:
  1. load train/val/test records from a split dataset,
  2. build one MMseqs2 DB and/or one Foldseek DB from train,
  3. emit separate val/test CSVs for each scoring scheme,
  4. fit a RandomForest-based MetaLearnerCombiner on validation labels,
  5. apply the fitted meta learner to the test member predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.models.baselines.foldseek import FoldseekBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline
from profuse.models.baselines.scoring import get_scoring_scheme
from profuse.models.ensemble.base import (
    EnsembleModel,
    FilePredictionEnsembleMember,
    GlobalFixedLabelSpace,
    MetaLearnerCombiner,
)
from profuse.models.schema.inputs import BatchProteinInput

LOGGER = logging.getLogger("mmseqs_foldseek_meta")

SEQUENCE_SCORING_SCHEMES = [
    "best_hit",
    "bitscore",
    "bitscore_identity",
    "query_norm_identity",
    "template_norm_identity",
    "aligned_norm_identity",
    "identity",
    "template_frequency",
    "max_query_norm_identity",
    "max_template_norm_identity",
    "max_aligned_norm_identity",
    "max_identity",
]

FOLDSEEK_SCORING_SCHEMES = [
    *SEQUENCE_SCORING_SCHEMES,
    "tm_score",
    "max_tm_score",
]

SCORING_ALIASES = {
    "s1_bitscore": "bitscore",
    "s2_bitscore_identity": "bitscore_identity",
}


def parse_csv_list(value: str | None, *, default: list[str]) -> list[str]:
    if value is None or value.strip() == "":
        return list(default)
    items = [SCORING_ALIASES.get(x.strip(), x.strip()) for x in value.split(",")]
    return [x for x in items if x]


def validate_scoring_schemes(schemes: Iterable[str], *, method: str) -> list[str]:
    out: list[str] = []
    for scheme in schemes:
        if scheme != "best_hit":
            get_scoring_scheme(scheme)
        if scheme in {"tm_score", "max_tm_score"} and method != "foldseek":
            raise ValueError(f"{scheme!r} is Foldseek-only; do not use it for {method}.")
        out.append(scheme)
    if not out:
        raise ValueError(f"No scoring schemes configured for {method}.")
    return out


def parse_aspects(value: str) -> list[str]:
    aspects = [x.strip().upper() for x in value.split(",") if x.strip()]
    allowed = {"MFO", "BPO", "CCO"}
    bad = [x for x in aspects if x not in allowed]
    if bad:
        raise ValueError(f"Invalid aspect(s) {bad}; expected some of {sorted(allowed)}")
    return aspects


def none_if_null(value: str | None) -> str | None:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    return value


def parse_optional_float(value: str | None) -> float | None:
    value = none_if_null(value)
    if value is None:
        return None
    return float(value)


def parse_gpu_flag(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("foldseek GPU flag must be auto, true, or false")


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def record_label_vector(record: ProteinRecord, label_map: dict[str, int], aspect: str) -> list[int]:
    labels = getattr(record, "labels", None)
    if labels is not None and len(labels) == len(label_map):
        return [int(x) for x in labels]

    vec = [0] * len(label_map)
    for term in record.get_go_terms(aspect):
        idx = label_map.get(term)
        if idx is not None:
            vec[idx] = 1
    return vec


def make_batches(
    records: list[ProteinRecord],
    *,
    label_map: dict[str, int],
    aspect: str,
    batch_size: int,
    include_labels: bool,
) -> list[BatchProteinInput]:
    batches: list[BatchProteinInput] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        kwargs = {}
        if include_labels:
            kwargs["labels"] = [record_label_vector(r, label_map, aspect) for r in chunk]
        batches.append(
            BatchProteinInput(
                protein_ids=[r.uid for r in chunk],
                sequences=[r.sequence or "" for r in chunk],
                **kwargs,
            )
        )
    return batches


def write_predictions(rows: list[tuple[str, str, float]], path: Path) -> Path:
    mkdir(path.parent)
    df = pd.DataFrame(rows, columns=["protein_id", "go_term_id", "score"])
    df.to_csv(path, index=False)
    LOGGER.info("Wrote %d prediction rows to %s", len(df), path)
    return path


def evaluate_and_write(
    model,
    dataset: ProteinDataset,
    *,
    scoring_scheme: str,
    output_path: Path,
    num_workers: int,
    batch_size: int,
) -> Path:
    model.scoring_scheme_name = scoring_scheme
    rows = model.evaluate_dataset(
        dataset=dataset,
        with_scores=True,
        num_workers=num_workers,
        batch_size=batch_size,
        use_batch=True,
        desc=f"{type(model).__name__} {scoring_scheme}",
    )
    return write_predictions(rows, output_path)


def load_split_dataset(args: argparse.Namespace, aspect: str) -> tuple[ProteinDatasetManager, ProteinDataset, ProteinDataset, ProteinDataset]:
    mgr = ProteinDatasetManager(
        source=args.dataset_source,
        format=args.dataset_format,
        aspect=aspect,
        dataset_name=args.dataset_name,
        download_if_missing=args.download_if_missing,
        transform_labels=True,
        report_stats=args.report_stats,
        support_threshold=args.support_threshold,
        go_obo_path=args.go_obo_path,
        exclude_generic=not args.keep_generic_terms,
    )
    mgr.ensure_ready()

    train = ProteinDataset.from_records(mgr.get_split_records("train"))
    val = ProteinDataset.from_records(mgr.get_split_records("val"))
    test = ProteinDataset.from_records(mgr.get_split_records("test"))

    if len(train.records) == 0:
        raise ValueError(f"No train records found for aspect={aspect}.")
    if len(val.records) == 0:
        raise ValueError(
            f"No validation records found for aspect={aspect}. This experiment trains "
            "the meta-learner on val, so use a dataset with a persisted val split."
        )
    if len(test.records) == 0:
        raise ValueError(f"No test records found for aspect={aspect}.")

    LOGGER.info(
        "Loaded aspect=%s train=%d val=%d test=%d labels=%d",
        aspect,
        len(train.records),
        len(val.records),
        len(test.records),
        len(mgr.go_terms_to_ids),
    )
    return mgr, train, val, test


def maybe_skip(path: Path, *, force: bool) -> bool:
    return path.exists() and not force


def run_mmseqs_members(
    args: argparse.Namespace,
    *,
    aspect: str,
    train: ProteinDataset,
    val: ProteinDataset,
    test: ProteinDataset,
    aspect_dir: Path,
    schemes: list[str],
) -> dict[str, dict[str, Path]]:
    if not args.run_mmseqs:
        return {}

    work_dir = mkdir(aspect_dir / "models" / "mmseqs2")
    model = MMSeqs2Baseline(
        scoring_scheme=schemes[0],
        k=args.k,
        coverage_threshold=args.coverage_threshold,
        evalue_threshold=args.e_value,
        sensitivity=args.mmseqs_sensitivity,
        max_predictions=args.max_predictions,
        mmseqs_exe=args.mmseqs_exe,
        work_dir=str(work_dir),
        db_basename="database",
    )
    model.train(train)

    outputs: dict[str, dict[str, Path]] = {}
    for scheme in schemes:
        member_name = f"mmseqs2_{scheme}"
        outputs[member_name] = {}
        for split_name, split_data in (("val", val), ("test", test)):
            out = aspect_dir / "predictions" / split_name / f"{member_name}.csv"
            if maybe_skip(out, force=args.force):
                LOGGER.info("Reusing existing %s", out)
            else:
                evaluate_and_write(
                    model,
                    split_data,
                    scoring_scheme=scheme,
                    output_path=out,
                    num_workers=args.num_workers,
                    batch_size=args.search_batch_size,
                )
            outputs[member_name][split_name] = out
    return outputs


def run_foldseek_members(
    args: argparse.Namespace,
    *,
    aspect: str,
    train: ProteinDataset,
    val: ProteinDataset,
    test: ProteinDataset,
    aspect_dir: Path,
    schemes: list[str],
) -> dict[str, dict[str, Path]]:
    if not args.run_foldseek:
        return {}

    structures_dir = Path(args.structures_dir or args.dataset_source).expanduser()
    if not structures_dir.exists():
        raise FileNotFoundError(
            f"Foldseek structure root does not exist: {structures_dir}. "
            "Pass --structures-dir explicitly."
        )

    work_dir = mkdir(aspect_dir / "models" / "foldseek")
    model = FoldseekBaseline(
        scoring_scheme=schemes[0],
        k=args.k,
        coverage_threshold=args.coverage_threshold,
        evalue_threshold=args.e_value,
        sensitivity=args.foldseek_sensitivity,
        max_predictions=args.max_predictions,
        foldseek_exe=args.foldseek_exe,
        work_dir=str(work_dir),
        db_basename="database",
        structure_suffix=args.structure_suffix,
        similarity_metric=args.foldseek_similarity_metric,
        use_gpu=args.foldseek_use_gpu,
    )
    model.prepare_training_structure_dir(
        train,
        structures_dir=structures_dir,
        structure_suffix=args.structure_suffix,
    )
    model.train(train)

    outputs: dict[str, dict[str, Path]] = {}
    for split_name, split_data in (("val", val), ("test", test)):
        model.prepare_query_structure_dir(
            split_data,
            structures_dir=structures_dir,
            structure_suffix=args.structure_suffix,
            dir_name=f"foldseek_{split_name}_structs",
        )
        for scheme in schemes:
            member_name = f"foldseek_{scheme}"
            outputs.setdefault(member_name, {})
            out = aspect_dir / "predictions" / split_name / f"{member_name}.csv"
            if maybe_skip(out, force=args.force):
                LOGGER.info("Reusing existing %s", out)
            else:
                evaluate_and_write(
                    model,
                    split_data,
                    scoring_scheme=scheme,
                    output_path=out,
                    num_workers=args.num_workers,
                    batch_size=args.search_batch_size,
                )
            outputs[member_name][split_name] = out
    return outputs


def fit_and_apply_meta_ensemble(
    args: argparse.Namespace,
    *,
    aspect: str,
    label_map: dict[str, int],
    val_records: list[ProteinRecord],
    test_records: list[ProteinRecord],
    member_outputs: dict[str, dict[str, Path]],
    aspect_dir: Path,
) -> tuple[Path, Path, Path]:
    if not member_outputs:
        raise ValueError("No member predictions were generated; cannot fit meta ensemble.")

    members_val = [
        FilePredictionEnsembleMember(name, str(paths["val"]))
        for name, paths in sorted(member_outputs.items())
    ]
    members_test = [
        FilePredictionEnsembleMember(name, str(paths["test"]))
        for name, paths in sorted(member_outputs.items())
    ]

    estimator = RandomForestClassifier(
        n_estimators=args.meta_n_estimators,
        random_state=args.meta_random_state,
        n_jobs=args.meta_n_jobs,
        class_weight=args.meta_class_weight,
    )
    combiner = MetaLearnerCombiner(meta_estimator=estimator)

    val_ensemble = EnsembleModel(
        members=members_val,
        label_space=GlobalFixedLabelSpace(label_map, unknown_label_policy="drop"),
        combiner=combiner,
    )
    val_batches = make_batches(
        val_records,
        label_map=label_map,
        aspect=aspect,
        batch_size=args.ensemble_batch_size,
        include_labels=True,
    )
    member_scores, labels = val_ensemble.collect_scores_(val_batches)
    combiner.fit(member_scores, labels)

    meta_dir = mkdir(aspect_dir / "meta_learner")
    meta_path = meta_dir / "random_forest.joblib"
    joblib.dump(combiner.meta_estimator, meta_path)
    LOGGER.info("Saved validation-trained meta learner to %s", meta_path)

    test_ensemble = EnsembleModel(
        members=members_test,
        label_space=GlobalFixedLabelSpace(label_map, unknown_label_policy="drop"),
        combiner=combiner,
    )
    test_batches = make_batches(
        test_records,
        label_map=label_map,
        aspect=aspect,
        batch_size=args.ensemble_batch_size,
        include_labels=False,
    )

    rows: list[tuple[str, str, float]] = []
    with torch.no_grad():
        for batch in test_batches:
            triples = test_ensemble.predict(
                batch,
                min_score=args.prediction_threshold,
                topk=args.topk,
            )
            rows.extend((t.protein_id, t.go_term_id, float(t.score)) for t in triples)

    test_pred_path = write_predictions(
        rows,
        aspect_dir / "predictions" / "test" / "ensemble_meta_rf.csv",
    )

    val_meta_batches = make_batches(
        val_records,
        label_map=label_map,
        aspect=aspect,
        batch_size=args.ensemble_batch_size,
        include_labels=False,
    )
    val_rows: list[tuple[str, str, float]] = []
    with torch.no_grad():
        for batch in val_meta_batches:
            triples = val_ensemble.predict(
                batch,
                min_score=args.prediction_threshold,
                topk=args.topk,
            )
            val_rows.extend((t.protein_id, t.go_term_id, float(t.score)) for t in triples)

    val_pred_path = write_predictions(
        val_rows,
        aspect_dir / "predictions" / "val" / "ensemble_meta_rf.csv",
    )
    return meta_path, val_pred_path, test_pred_path


def run_aspect(args: argparse.Namespace, aspect: str) -> dict[str, str | int | list[str]]:
    aspect_dir = mkdir(Path(args.output_root) / aspect)
    mgr, train, val, test = load_split_dataset(args, aspect)
    label_map = {str(k): int(v) for k, v in mgr.go_terms_to_ids.items()}
    label_map_path = aspect_dir / "label_map.json"
    label_map_path.write_text(json.dumps(label_map, indent=2, sort_keys=True))

    mmseqs_schemes = validate_scoring_schemes(
        parse_csv_list(args.mmseqs_scoring, default=SEQUENCE_SCORING_SCHEMES),
        method="mmseqs2",
    )
    foldseek_schemes = validate_scoring_schemes(
        parse_csv_list(args.foldseek_scoring, default=FOLDSEEK_SCORING_SCHEMES),
        method="foldseek",
    )

    member_outputs: dict[str, dict[str, Path]] = {}
    member_outputs.update(
        run_mmseqs_members(
            args,
            aspect=aspect,
            train=train,
            val=val,
            test=test,
            aspect_dir=aspect_dir,
            schemes=mmseqs_schemes,
        )
    )
    member_outputs.update(
        run_foldseek_members(
            args,
            aspect=aspect,
            train=train,
            val=val,
            test=test,
            aspect_dir=aspect_dir,
            schemes=foldseek_schemes,
        )
    )

    members_json = aspect_dir / "members.json"
    members_json.write_text(
        json.dumps(
            {
                name: {split: str(path) for split, path in paths.items()}
                for name, paths in sorted(member_outputs.items())
            },
            indent=2,
            sort_keys=True,
        )
    )

    meta_path, val_pred_path, test_pred_path = fit_and_apply_meta_ensemble(
        args,
        aspect=aspect,
        label_map=label_map,
        val_records=list(val.records.values()),
        test_records=list(test.records.values()),
        member_outputs=member_outputs,
        aspect_dir=aspect_dir,
    )

    summary = {
        "aspect": aspect,
        "train_proteins": len(train.records),
        "val_proteins": len(val.records),
        "test_proteins": len(test.records),
        "num_labels": len(label_map),
        "mmseqs_scoring": mmseqs_schemes if args.run_mmseqs else [],
        "foldseek_scoring": foldseek_schemes if args.run_foldseek else [],
        "num_members": len(member_outputs),
        "label_map": str(label_map_path),
        "members": str(members_json),
        "meta_estimator": str(meta_path),
        "val_meta_predictions": str(val_pred_path),
        "test_meta_predictions": str(test_pred_path),
    }
    (aspect_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep MMseqs2/Foldseek scoring schemes and train a RandomForest "
            "meta-learner on validation predictions."
        )
    )
    parser.add_argument("--dataset-source", default="data/benchmarks/profuse-cafa5")
    parser.add_argument("--dataset-format", default=None)
    parser.add_argument("--dataset-name", default="profuse-cafa5")
    parser.add_argument("--download-if-missing", action="store_true")
    parser.add_argument("--go-obo-path", default=None)
    parser.add_argument("--support-threshold", type=int, default=None)
    parser.add_argument("--keep-generic-terms", action="store_true")
    parser.add_argument("--report-stats", action="store_true")
    parser.add_argument("--aspects", default="MFO,BPO,CCO")
    parser.add_argument(
        "--output-root",
        default="experiments/runs/mmseqs_foldseek_scoring_meta_ensemble",
    )

    parser.add_argument("--run-mmseqs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-foldseek", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mmseqs-scoring", default=None)
    parser.add_argument("--foldseek-scoring", default=None)
    parser.add_argument("--mmseqs-exe", default="mmseqs")
    parser.add_argument("--foldseek-exe", default="foldseek")
    parser.add_argument("--mmseqs-sensitivity", default="sensitive")
    parser.add_argument("--foldseek-sensitivity", type=float, default=9.5)
    parser.add_argument("--foldseek-use-gpu", type=parse_gpu_flag, default=None)
    parser.add_argument("--foldseek-similarity-metric", choices=["pident", "tm_score"], default="tm_score")
    parser.add_argument("--structures-dir", default=None)
    parser.add_argument("--structure-suffix", default=".pdb")

    parser.add_argument("--k", type=int, default=300)
    parser.add_argument("--max-predictions", type=int, default=-1)
    parser.add_argument("--e-value", type=float, default=1e-3)
    parser.add_argument("--coverage-threshold", type=parse_optional_float, default=None)
    parser.add_argument("--num-workers", type=int, default=20)
    parser.add_argument("--search-batch-size", type=int, default=5000)
    parser.add_argument("--ensemble-batch-size", type=int, default=128)
    parser.add_argument("--prediction-threshold", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--force", action="store_true")

    parser.add_argument("--meta-n-estimators", type=int, default=300)
    parser.add_argument("--meta-n-jobs", type=int, default=-1)
    parser.add_argument("--meta-random-state", type=int, default=42)
    parser.add_argument("--meta-class-weight", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.dataset_format = none_if_null(args.dataset_format)
    args.dataset_name = none_if_null(args.dataset_name)
    args.go_obo_path = none_if_null(args.go_obo_path)
    args.structures_dir = none_if_null(args.structures_dir)
    args.coverage_threshold = parse_optional_float(args.coverage_threshold)
    aspects = parse_aspects(args.aspects)
    mkdir(Path(args.output_root))

    summaries = [run_aspect(args, aspect) for aspect in aspects]
    summary_path = Path(args.output_root) / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, sort_keys=True))
    LOGGER.info("Experiment complete. Summary: %s", summary_path)


if __name__ == "__main__":
    main()
