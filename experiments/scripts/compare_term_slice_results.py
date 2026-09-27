#!/usr/bin/env python3
"""Compare benchmark best metrics across overall and term-filtered slices."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
import math


ASPECT_ORDER = {"MFO": 0, "BPO": 1, "CCO": 2}


@dataclass
class MetricSummary:
    fmax: str = ""
    tau_fmax: str = ""
    smin: str = ""
    tau_smin: str = ""
    aupr: str = ""


@dataclass
class SliceStats:
    terms: str = ""
    supported_terms: str = ""
    mean_support: str = ""
    mean_support_pos: str = ""


@dataclass
class ComparisonRow:
    slice_name: str
    aspect: str
    left_terms: str = ""
    right_terms: str = ""
    left_supported_terms: str = ""
    right_supported_terms: str = ""
    left_mean_support: str = ""
    right_mean_support: str = ""
    left_mean_support_pos: str = ""
    right_mean_support_pos: str = ""
    left_fmax: str = ""
    right_fmax: str = ""
    delta_fmax: str = ""
    left_smin: str = ""
    right_smin: str = ""
    delta_smin: str = ""
    left_aupr: str = ""
    right_aupr: str = ""
    delta_aupr: str = ""
    left_tau_fmax: str = ""
    right_tau_fmax: str = ""
    left_tau_smin: str = ""
    right_tau_smin: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two benchmark result directories across All + term-filtered slices."
    )
    parser.add_argument("--left-dir", required=True, help="Left benchmark result directory.")
    parser.add_argument("--right-dir", required=True, help="Right benchmark result directory.")
    parser.add_argument("--left-label", default="left", help="Label for left result set.")
    parser.add_argument("--right-label", default="right", help="Label for right result set.")
    parser.add_argument("--output-csv", default=None, help="Optional path to save the comparison as CSV.")
    return parser.parse_args()


def parse_best_metrics(path: Path) -> tuple[str, MetricSummary]:
    metrics = {"f": None, "s": None, "aupr": None}
    aspect = ""

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            best_metric = (row.get("best_metric") or "").strip()
            if best_metric not in metrics:
                continue
            if not aspect:
                aspect = (row.get("ns") or "").strip()
            metrics[best_metric] = row

    if not aspect:
        raise ValueError(f"No best-metric rows found in {path}")

    return aspect, MetricSummary(
        fmax=(metrics["f"] or {}).get("f", ""),
        tau_fmax=(metrics["f"] or {}).get("tau", ""),
        smin=(metrics["s"] or {}).get("s", ""),
        tau_smin=(metrics["s"] or {}).get("tau", ""),
        aupr=(metrics["aupr"] or {}).get("aupr", ""),
    )


def _safe_float(raw: str) -> float | None:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _format_num(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    if math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def parse_slice_name(slice_name: str) -> tuple[str, float, float] | None:
    if slice_name == "All":
        return None
    if "_" not in slice_name or "-" not in slice_name:
        raise ValueError(f"Unsupported slice name format: {slice_name}")
    prop, rng = slice_name.split("_", 1)
    lo_s, hi_s = rng.split("-", 1)
    lo = float(lo_s)
    hi = float("inf") if hi_s == "max" else float(hi_s)
    # Same column mapping as profuse.evaluation.term_slices._normalize_property_name.
    canonical = {"ic": "ia", "frequency": "train_frequency", "test_support": "support"}.get(prop, prop)
    return canonical, lo, hi


def load_term_rows(path: Path) -> tuple[str, list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    aspect = ""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
            if not aspect:
                aspect = (row.get("ns") or "").strip()
    if not aspect:
        raise ValueError(f"No term rows found in {path}")
    return aspect, rows


def dedupe_term_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Collapse repeated per-term rows in metrics_terms_best.csv to one row per term_id."""
    deduped: dict[str, dict[str, str]] = {}
    for row in rows:
        term_id = (row.get("term_id") or "").strip()
        if not term_id:
            continue
        deduped.setdefault(term_id, row)
    return list(deduped.values())


def compute_slice_stats(
    term_rows_by_aspect: dict[str, list[dict[str, str]]],
    slice_name: str,
) -> dict[tuple[str, str], SliceStats]:
    stats: dict[tuple[str, str], SliceStats] = {}
    parsed = parse_slice_name(slice_name)

    for aspect, rows in term_rows_by_aspect.items():
        if parsed is None:
            kept = rows
        else:
            prop, lo, hi = parsed
            kept = []
            for row in rows:
                value = _safe_float(row.get(prop, ""))
                if value is None:
                    continue
                if math.isinf(hi):
                    ok = value >= lo
                elif lo == hi:
                    ok = value == lo
                else:
                    ok = lo <= value < hi
                if ok:
                    kept.append(row)

        supports = []
        supports_pos = []
        for row in kept:
            support = _safe_float(row.get("support", row.get("frequency", "")))
            if support is None:
                continue
            supports.append(support)
            if support > 0:
                supports_pos.append(support)

        mean_support = sum(supports) / len(supports) if supports else None
        mean_support_pos = sum(supports_pos) / len(supports_pos) if supports_pos else None

        stats[(slice_name, aspect)] = SliceStats(
            terms=str(len(kept)),
            supported_terms=str(len(supports_pos)),
            mean_support=_format_num(mean_support),
            mean_support_pos=_format_num(mean_support_pos),
        )

    return stats


def scan_result_dir(result_dir: Path) -> tuple[dict[tuple[str, str], MetricSummary], list[str]]:
    data: dict[tuple[str, str], MetricSummary] = {}
    warnings: list[str] = []

    root_best_dir = result_dir / "best"
    if root_best_dir.is_dir():
        for path in sorted(root_best_dir.glob("*_metrics_best.csv")):
            try:
                aspect, summary = parse_best_metrics(path)
                data[("All", aspect)] = summary
            except Exception as exc:
                warnings.append(f"failed to parse {path}: {exc}")
    else:
        warnings.append(f"missing root best directory: {root_best_dir}")

    term_filtered_root = result_dir / "term_filtered"
    if term_filtered_root.is_dir():
        for slice_dir in sorted(p for p in term_filtered_root.iterdir() if p.is_dir()):
            found = False
            for path in sorted(slice_dir.glob("*metrics_best.csv")):
                try:
                    aspect, summary = parse_best_metrics(path)
                    data[(slice_dir.name, aspect)] = summary
                    found = True
                except Exception as exc:
                    warnings.append(f"failed to parse {path}: {exc}")
            if not found:
                warnings.append(f"no metrics_best.csv files found in {slice_dir}")
    else:
        warnings.append(f"missing term_filtered directory: {term_filtered_root}")

    return data, warnings


def scan_term_stats(result_dir: Path) -> tuple[dict[tuple[str, str], SliceStats], list[str]]:
    data: dict[tuple[str, str], SliceStats] = {}
    warnings: list[str] = []

    all_dir = result_dir / "all"
    if not all_dir.is_dir():
        warnings.append(f"missing all directory for term stats: {all_dir}")
        return data, warnings

    term_rows_by_aspect: dict[str, list[dict[str, str]]] = {}
    for path in sorted(all_dir.glob("*_metrics_terms_best.csv")):
        try:
            aspect, rows = load_term_rows(path)
            term_rows_by_aspect[aspect] = dedupe_term_rows(rows)
        except Exception as exc:
            warnings.append(f"failed to parse {path}: {exc}")

    if not term_rows_by_aspect:
        warnings.append(f"no metrics_terms_best files found in: {all_dir}")
        return data, warnings

    slice_names = {"All"}
    term_filtered_root = result_dir / "term_filtered"
    if term_filtered_root.is_dir():
        for slice_dir in term_filtered_root.iterdir():
            if slice_dir.is_dir():
                slice_names.add(slice_dir.name)

    for slice_name in sorted(slice_names, key=lambda name: (0 if name == "All" else 1, name)):
        try:
            data.update(compute_slice_stats(term_rows_by_aspect, slice_name))
        except Exception as exc:
            warnings.append(f"failed to compute slice stats for {slice_name} in {result_dir}: {exc}")

    return data, warnings


def fmt_delta(left: str, right: str) -> str:
    if not left or not right:
        return ""
    try:
        return f"{float(right) - float(left):+.4f}"
    except ValueError:
        return ""


def build_rows(
    left_data: dict[tuple[str, str], MetricSummary],
    right_data: dict[tuple[str, str], MetricSummary],
    left_stats: dict[tuple[str, str], SliceStats],
    right_stats: dict[tuple[str, str], SliceStats],
) -> list[ComparisonRow]:
    keys = sorted(
        set(left_data) | set(right_data) | set(left_stats) | set(right_stats),
        key=lambda key: (0 if key[0] == "All" else 1, key[0], ASPECT_ORDER.get(key[1], 99)),
    )

    rows: list[ComparisonRow] = []
    for slice_name, aspect in keys:
        left = left_data.get((slice_name, aspect), MetricSummary())
        right = right_data.get((slice_name, aspect), MetricSummary())
        left_stat = left_stats.get((slice_name, aspect), SliceStats())
        right_stat = right_stats.get((slice_name, aspect), SliceStats())
        rows.append(
            ComparisonRow(
                slice_name=slice_name,
                aspect=aspect,
                left_terms=left_stat.terms,
                right_terms=right_stat.terms,
                left_supported_terms=left_stat.supported_terms,
                right_supported_terms=right_stat.supported_terms,
                left_mean_support=left_stat.mean_support,
                right_mean_support=right_stat.mean_support,
                left_mean_support_pos=left_stat.mean_support_pos,
                right_mean_support_pos=right_stat.mean_support_pos,
                left_fmax=left.fmax,
                right_fmax=right.fmax,
                delta_fmax=fmt_delta(left.fmax, right.fmax),
                left_smin=left.smin,
                right_smin=right.smin,
                delta_smin=fmt_delta(left.smin, right.smin),
                left_aupr=left.aupr,
                right_aupr=right.aupr,
                delta_aupr=fmt_delta(left.aupr, right.aupr),
                left_tau_fmax=left.tau_fmax,
                right_tau_fmax=right.tau_fmax,
                left_tau_smin=left.tau_smin,
                right_tau_smin=right.tau_smin,
            )
        )
    return rows


def format_table(rows: list[ComparisonRow], left_label: str, right_label: str) -> str:
    columns = [
        ("slice_name", "slice"),
        ("aspect", "aspect"),
        ("left_terms", f"{left_label}_terms"),
        ("right_terms", f"{right_label}_terms"),
        ("left_supported_terms", f"{left_label}_terms_pos"),
        ("right_supported_terms", f"{right_label}_terms_pos"),
        ("left_mean_support", f"{left_label}_mean_sup"),
        ("right_mean_support", f"{right_label}_mean_sup"),
        ("left_mean_support_pos", f"{left_label}_mean_sup_pos"),
        ("right_mean_support_pos", f"{right_label}_mean_sup_pos"),
        ("left_fmax", f"{left_label}_fmax"),
        ("right_fmax", f"{right_label}_fmax"),
        ("delta_fmax", "delta_fmax"),
        ("left_smin", f"{left_label}_smin"),
        ("right_smin", f"{right_label}_smin"),
        ("delta_smin", "delta_smin"),
        ("left_aupr", f"{left_label}_aupr"),
        ("right_aupr", f"{right_label}_aupr"),
        ("delta_aupr", "delta_aupr"),
        ("left_tau_fmax", f"{left_label}_tau_f"),
        ("right_tau_fmax", f"{right_label}_tau_f"),
        ("left_tau_smin", f"{left_label}_tau_s"),
        ("right_tau_smin", f"{right_label}_tau_s"),
    ]

    widths = []
    for attr, header in columns:
        width = len(header)
        for row in rows:
            width = max(width, len(str(getattr(row, attr))))
        widths.append(width)

    def render_line(values: list[str]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, widths))

    header = render_line([header for _, header in columns])
    separator = render_line(["-" * width for width in widths])
    body = [
        render_line([str(getattr(row, attr)) for attr, _ in columns])
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def write_csv(path: Path, rows: list[ComparisonRow], left_label: str, right_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "slice",
                "aspect",
                f"{left_label}_terms",
                f"{right_label}_terms",
                f"{left_label}_terms_pos",
                f"{right_label}_terms_pos",
                f"{left_label}_mean_sup",
                f"{right_label}_mean_sup",
                f"{left_label}_mean_sup_pos",
                f"{right_label}_mean_sup_pos",
                f"{left_label}_fmax",
                f"{right_label}_fmax",
                "delta_fmax",
                f"{left_label}_smin",
                f"{right_label}_smin",
                "delta_smin",
                f"{left_label}_aupr",
                f"{right_label}_aupr",
                "delta_aupr",
                f"{left_label}_tau_f",
                f"{right_label}_tau_f",
                f"{left_label}_tau_s",
                f"{right_label}_tau_s",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.slice_name,
                    row.aspect,
                    row.left_terms,
                    row.right_terms,
                    row.left_supported_terms,
                    row.right_supported_terms,
                    row.left_mean_support,
                    row.right_mean_support,
                    row.left_mean_support_pos,
                    row.right_mean_support_pos,
                    row.left_fmax,
                    row.right_fmax,
                    row.delta_fmax,
                    row.left_smin,
                    row.right_smin,
                    row.delta_smin,
                    row.left_aupr,
                    row.right_aupr,
                    row.delta_aupr,
                    row.left_tau_fmax,
                    row.right_tau_fmax,
                    row.left_tau_smin,
                    row.right_tau_smin,
                ]
            )


def main() -> int:
    args = parse_args()
    left_dir = Path(args.left_dir)
    right_dir = Path(args.right_dir)

    left_data, left_warnings = scan_result_dir(left_dir)
    right_data, right_warnings = scan_result_dir(right_dir)
    left_stats, left_stat_warnings = scan_term_stats(left_dir)
    right_stats, right_stat_warnings = scan_term_stats(right_dir)

    for warning in [*left_warnings, *right_warnings, *left_stat_warnings, *right_stat_warnings]:
        print(f"warning: {warning}", file=sys.stderr)

    rows = build_rows(left_data, right_data, left_stats, right_stats)
    if not rows:
        print("No comparison rows found.", file=sys.stderr)
        return 1

    print(format_table(rows, args.left_label, args.right_label))

    if args.output_csv:
        write_csv(Path(args.output_csv), rows, args.left_label, args.right_label)
        print(f"\nSaved CSV comparison to {args.output_csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
