from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_MODEL_REPOS = (
    "lifelu/deepgoplus-w-esm1b-cafa3-mfo-s10-02032026",
)

ASPECT_PATTERNS = {
    "MFO": re.compile(r"(?:^|[-_/])mfo(?:$|[-_/])", re.IGNORECASE),
    "BPO": re.compile(r"(?:^|[-_/])bpo(?:$|[-_/])", re.IGNORECASE),
    "CCO": re.compile(r"(?:^|[-_/])cco(?:$|[-_/])", re.IGNORECASE),
}

LOGGER = logging.getLogger("eval_hf_min10_models")


@dataclass(frozen=True)
class BenchmarkLayout:
    key: str
    benchmark_id: str
    benchmark_dir: Path
    go_obo_path: Path
    test_subset_manifest: Path


@dataclass(frozen=True)
class ModelRunPlan:
    repo_id: str
    aspect: str
    benchmark: BenchmarkLayout
    prediction_csv: Path
    results_dir: Path


def _repo_slug(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", repo_id.strip("/"))


def _infer_aspect(repo_id: str) -> str:
    for aspect, pattern in ASPECT_PATTERNS.items():
        if pattern.search(repo_id):
            return aspect
    raise ValueError(
        f"Could not infer ontology aspect from repo id '{repo_id}'. "
        "Expected one of MFO/BPO/CCO in the model name."
    )


def _infer_benchmark_key(repo_id: str) -> str:
    repo_norm = repo_id.lower()
    if "cafa3" in repo_norm:
        return "cafa3_min10"
    if any(token in repo_norm for token in ("pcafa5", "profuse-cafa5", "cafa5")):
        return "cafa5_min10"
    raise ValueError(
        f"Could not infer min10 benchmark family from repo id '{repo_id}'. "
        "Expected a CAFA3 or CAFA5-style model name."
    )


def _first_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _resolve_benchmark_layout(args: argparse.Namespace, repo_id: str) -> BenchmarkLayout:
    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    key = _infer_benchmark_key(repo_id)

    if key == "cafa3_min10":
        benchmark_id = args.cafa3_benchmark_id
        benchmark_dir = benchmark_root / benchmark_id
        explicit_obo = Path(args.cafa3_go_obo).expanduser().resolve() if args.cafa3_go_obo else None
        go_obo = explicit_obo or _first_existing(
            (
                benchmark_dir / "go.obo",
                benchmark_dir / "go-basic.obo",
                benchmark_root / "cafa3" / "go.obo",
                benchmark_root / "cafa3" / "go-basic.obo",
            )
        )
    else:
        benchmark_id = args.cafa5_benchmark_id
        benchmark_dir = benchmark_root / benchmark_id
        explicit_obo = Path(args.cafa5_go_obo).expanduser().resolve() if args.cafa5_go_obo else None
        go_obo = explicit_obo or _first_existing(
            (
                benchmark_dir / "go-basic.obo",
                benchmark_dir / "go.obo",
                benchmark_root / "cafa5" / "go-basic.obo",
                benchmark_root / "cafa5" / "go.obo",
            )
        )

    test_subset_manifest = benchmark_dir / "test.csv"

    if not benchmark_dir.is_dir():
        raise FileNotFoundError(
            f"Benchmark directory does not exist: {benchmark_dir}. "
            "Create or download the min10 benchmark first."
        )
    if go_obo is None:
        raise FileNotFoundError(
            f"Could not find a GO OBO file for {benchmark_id}. "
            "Pass an explicit --cafa3-go-obo or --cafa5-go-obo."
        )
    if not test_subset_manifest.is_file():
        raise FileNotFoundError(
            f"Missing test subset manifest: {test_subset_manifest}. "
            "The min10 benchmark must include test.csv for subset evaluation."
        )

    return BenchmarkLayout(
        key=key,
        benchmark_id=benchmark_id,
        benchmark_dir=benchmark_dir,
        go_obo_path=go_obo,
        test_subset_manifest=test_subset_manifest,
    )


def _build_run_plan(args: argparse.Namespace, repo_id: str) -> ModelRunPlan:
    layout = _resolve_benchmark_layout(args, repo_id)
    aspect = _infer_aspect(repo_id)
    repo_slug = _repo_slug(repo_id)

    prediction_csv = (
        Path(args.predictions_root).expanduser().resolve()
        / layout.benchmark_id
        / repo_slug
        / args.split
        / "predictions.csv"
    )
    results_dir = (
        Path(args.results_root).expanduser().resolve()
        / layout.benchmark_id
        / repo_slug
        / args.split
    )
    return ModelRunPlan(
        repo_id=repo_id,
        aspect=aspect,
        benchmark=layout,
        prediction_csv=prediction_csv,
        results_dir=results_dir,
    )


def _resolve_runtime_device(device: str, map_location: str) -> tuple[str, str]:
    import torch

    resolved_device = device
    resolved_map_location = map_location
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    if map_location == "auto":
        resolved_map_location = "cuda:0" if torch.cuda.is_available() else "cpu"
    return resolved_device, resolved_map_location


def _run_inference(plan: ModelRunPlan, args: argparse.Namespace) -> dict[str, Any]:
    import pandas as pd

    from profuse.data.modules.datamodule import ProteinDataModule
    from profuse.inference import _extract_id_to_go_from_model, _realign_dataset_label_space_to_model
    from profuse.label_space import (
        ensure_label_space_match,
        id2label_to_label2id,
        normalize_label2id,
        write_prediction_label_map,
    )
    from profuse.models.hub import load_pretrained_model

    device, map_location = _resolve_runtime_device(args.device, args.map_location)
    LOGGER.info("Loading model from HF: %s", plan.repo_id)
    model = load_pretrained_model(
        plan.repo_id,
        cache_dir=args.hf_cache_dir,
        local_files_only=bool(args.local_files_only),
        token=args.hf_token,
        map_location=map_location,
        strict=bool(args.strict),
    )

    model_aspect = getattr(model, "aspect", None)
    if model_aspect and str(model_aspect).upper() != plan.aspect:
        raise ValueError(
            f"Aspect inferred from repo id ({plan.aspect}) does not match model metadata "
            f"({model_aspect}) for {plan.repo_id}."
        )

    dm = ProteinDataModule(
        source=str(plan.benchmark.benchmark_dir),
        format="split_proteins",
        aspect=plan.aspect,
        dataset_name=plan.benchmark.benchmark_id,
        download_if_missing=False,
        transform_labels=True,
        go_obo_path=str(plan.benchmark.go_obo_path),
        dataset_type="sequence",
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        device=device,
    )
    dm.setup(stage=args.split)

    id_to_go = _extract_id_to_go_from_model(model)
    model_label2id = getattr(model, "label2id", None)
    if not isinstance(model_label2id, dict) or not model_label2id:
        model_label2id = id2label_to_label2id(id_to_go) if id_to_go is not None else None
    if isinstance(model_label2id, dict) and model_label2id:
        model_label2id = normalize_label2id(model_label2id)
        _realign_dataset_label_space_to_model(
            model_label2id=model_label2id,
            dataset_manager=dm.mgr,
            dataset_split=args.split,
        )
        ensure_label_space_match(
            expected_label2id=model_label2id,
            actual_label2id=dm.mgr.go_terms_to_ids,
            expected_name="model checkpoint label space",
            actual_name=f"inference dataset label space ({args.split})",
        )

    if hasattr(model, "bind_dataset"):
        model.bind_dataset(dm.mgr)
        if id_to_go is None:
            id_to_go = _extract_id_to_go_from_model(model)
            if id_to_go is not None:
                model_label2id = id2label_to_label2id(id_to_go)

    if args.split == "val":
        loader = dm.val_dataloader()
    else:
        loader = dm.test_dataloader()
    if loader is None:
        raise RuntimeError(
            f"No dataloader available for split '{args.split}' under {plan.benchmark.benchmark_dir}."
        )

    model.to(device)
    model.eval()
    rows = model.predict_loader(
        loader,
        device=device,
        threshold=float(args.threshold),
        id_to_go=id_to_go,
        apply_sigmoid=True,
    )

    plan.prediction_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["protein_id", "go_term_id", "score"])
    df.to_csv(plan.prediction_csv, index=False)

    label_map_path = None
    if isinstance(model_label2id, dict) and model_label2id:
        label_map_path = write_prediction_label_map(plan.prediction_csv, model_label2id)

    return {
        "prediction_csv": str(plan.prediction_csv),
        "prediction_rows": int(len(rows)),
        "prediction_label_map": str(label_map_path) if label_map_path is not None else None,
        "runtime_device": device,
        "runtime_map_location": map_location,
    }


def _run_evaluation(plan: ModelRunPlan, args: argparse.Namespace) -> dict[str, Any]:
    from profuse.evaluation.evaluator import Evaluator
    from profuse.evaluation.resource_resolution import resolve_evaluation_ia_file

    plan.results_dir.mkdir(parents=True, exist_ok=True)
    valid_rel = ("is_a", "part_of")
    ia_file = resolve_evaluation_ia_file(
        ground_truth=str(plan.benchmark.benchmark_dir),
        go_obo_path=plan.benchmark.go_obo_path,
        ia_file=None,
        valid_rel=valid_rel,
        allow_orphans=True,
        output_root=plan.results_dir,
    )

    evaluator = Evaluator(
        obo_file=plan.benchmark.go_obo_path,
        predictions=plan.prediction_csv,
        ground_truth=str(plan.benchmark.benchmark_dir),
        ia_file=ia_file,
        valid_rel=valid_rel,
        allow_orphans=True,
        th_step=float(args.th_step),
        n_cpu=int(args.n_cpu),
        exclude_generic=bool(args.exclude_generic),
        split=args.split,
        test_subset_manifest=plan.benchmark.test_subset_manifest,
        test_subsets=list(args.test_subset) if args.test_subset else None,
    )
    results = evaluator.evaluate(save_dir=str(plan.results_dir), plot=bool(args.plot))
    return {
        "results_dir": str(plan.results_dir),
        "ia_file": str(ia_file) if ia_file is not None else None,
        "evaluated_prediction_files": [str(path) for path in results.keys()],
    }


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load ProFuSE-compatible Hugging Face models, run inference on the "
            "min10 benchmark test split, and evaluate with test.csv subset columns."
        )
    )
    parser.add_argument(
        "--model-repo",
        dest="model_repos",
        action="append",
        default=[],
        help=(
            "Hugging Face model repo id. Repeat to evaluate multiple models. "
            f"Defaults to: {', '.join(DEFAULT_MODEL_REPOS)}"
        ),
    )
    parser.add_argument(
        "--benchmark-root",
        default=str(PROJECT_ROOT / "data" / "benchmarks"),
        help="Root directory containing local benchmark folders.",
    )
    parser.add_argument(
        "--cafa3-benchmark-id",
        default="profuse-cafa3-l-min10",
        help="Benchmark directory name for the CAFA3 min10 variant.",
    )
    parser.add_argument(
        "--cafa5-benchmark-id",
        default="profuse-cafa5-l-min10",
        help="Benchmark directory name for the CAFA5 min10 variant.",
    )
    parser.add_argument("--cafa3-go-obo", default=None, help="Optional explicit GO OBO path for CAFA3 min10.")
    parser.add_argument("--cafa5-go-obo", default=None, help="Optional explicit GO OBO path for CAFA5 min10.")
    parser.add_argument(
        "--predictions-root",
        default=str(PROJECT_ROOT / "predictions" / "hf_min10"),
        help="Root directory for generated prediction CSV files.",
    )
    parser.add_argument(
        "--results-root",
        default=str(PROJECT_ROOT / "results" / "hf_min10"),
        help="Root directory for evaluation outputs.",
    )
    parser.add_argument("--split", default="test", choices=("test", "val"), help="Dataset split to run.")
    parser.add_argument("--threshold", type=float, default=0.0, help="Prediction threshold.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="Inference dataloader workers.")
    parser.add_argument("--device", default="auto", help="Runtime device: cpu, cuda, or auto.")
    parser.add_argument("--map-location", default="auto", help="Torch map_location for checkpoint loading.")
    parser.add_argument("--hf-cache-dir", default=None, help="Optional Hugging Face cache directory.")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face token.")
    parser.add_argument("--local-files-only", action="store_true", help="Load only from the local HF cache.")
    parser.add_argument("--strict", action="store_true", help="Use strict checkpoint loading.")
    parser.add_argument("--th-step", type=float, default=0.001, help="Evaluator threshold grid step.")
    parser.add_argument("--n-cpu", type=int, default=0, help="Evaluator worker count hint.")
    parser.add_argument(
        "--exclude-generic",
        action="store_true",
        default=True,
        help="Exclude generic ontology root terms during evaluation.",
    )
    parser.add_argument(
        "--test-subset",
        action="append",
        default=[],
        help="Subset column(s) from test.csv to evaluate. Repeat or comma-separate values.",
    )
    parser.add_argument("--plot", action="store_true", help="Generate evaluator plots.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved run plan without loading models.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def _normalize_test_subsets(values: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in values:
        for item in str(raw).split(","):
            value = item.strip()
            if not value or value in seen:
                continue
            normalized.append(value)
            seen.add(value)
    return normalized


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    args.test_subset = _normalize_test_subsets(args.test_subset)
    model_repos = args.model_repos or list(DEFAULT_MODEL_REPOS)

    summary: dict[str, Any] = {
        "models": [],
        "dry_run": bool(args.dry_run),
    }

    for repo_id in model_repos:
        plan = _build_run_plan(args, repo_id)
        entry: dict[str, Any] = {
            "plan": {
                "repo_id": plan.repo_id,
                "aspect": plan.aspect,
                "benchmark": asdict(plan.benchmark),
                "prediction_csv": str(plan.prediction_csv),
                "results_dir": str(plan.results_dir),
            }
        }
        if not args.dry_run:
            LOGGER.info(
                "Running model=%s benchmark=%s aspect=%s",
                plan.repo_id,
                plan.benchmark.benchmark_id,
                plan.aspect,
            )
            entry["inference"] = _run_inference(plan, args)
            entry["evaluation"] = _run_evaluation(plan, args)
        summary["models"].append(entry)

    json.dump(summary, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
