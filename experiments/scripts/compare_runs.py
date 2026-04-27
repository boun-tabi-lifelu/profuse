#!/usr/bin/env python3
"""Compare two profuse result directories across aspects and term slices.

Expected directory layout (as produced by `profuse benchmark run`):

  <run_dir>/<split>/<aspect>/<slice_name>/metrics_best.csv
  <run_dir>/<split>/<aspect>/<slice_name>/metrics_summary.csv

Examples
--------
  python experiments/scripts/compare_runs.py \\
      --left-dir  results/protein_embedding_mlp_fmax_bce_mfo \\
      --right-dir results/protein_embedding_mlp_fmax_zlpr_mfo \\
      --left-label bce --right-label zlpr

  python experiments/scripts/compare_runs.py \\
      --left-dir  results/run_a  --right-dir results/run_b \\
      --split val --output-csv comparisons/a_vs_b_val.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

ASPECT_ORDER = {"MFO": 0, "BPO": 1, "CCO": 2}

SLICE_ORDER = {
    "All": 0,
    "All_terms_frequency_10_20": 1,
    "All_terms_frequency_20_50": 2,
    "All_terms_frequency_50_100": 3,
    "All_terms_frequency_100_max": 4,
    "All_terms_depth_0_4": 5,
    "All_terms_depth_4_7": 6,
    "All_terms_depth_7_10": 7,
    "All_terms_depth_10_max": 8,
}


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class SliceMetrics:
    fmax: str = ""
    tau_fmax: str = ""
    smin: str = ""
    tau_smin: str = ""
    aupr: str = ""
    aupr_w: str = ""
    aupr_term_macro: str = ""


@dataclass
class CompRow:
    slice: str
    aspect: str
    left_fmax: str = ""
    right_fmax: str = ""
    delta_fmax: str = ""
    left_smin: str = ""
    right_smin: str = ""
    delta_smin: str = ""
    left_aupr: str = ""
    right_aupr: str = ""
    delta_aupr: str = ""
    left_aupr_w: str = ""
    right_aupr_w: str = ""
    delta_aupr_w: str = ""
    left_aupr_tm: str = ""
    right_aupr_tm: str = ""
    delta_aupr_tm: str = ""
    left_tau_fmax: str = ""
    right_tau_fmax: str = ""
    left_tau_smin: str = ""
    right_tau_smin: str = ""


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #

def _safe(val: str | None, digits: int = 4) -> str:
    if not val:
        return ""
    try:
        return f"{float(val):.{digits}f}"
    except ValueError:
        return val.strip()


def _delta(left: str, right: str) -> str:
    try:
        d = float(right) - float(left)
        return f"{d:+.4f}"
    except (TypeError, ValueError):
        return ""


def parse_metrics_best(path: Path) -> SliceMetrics:
    """Read fmax, smin, tau from metrics_best.csv."""
    m = SliceMetrics()
    try:
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("best_metric") or "").strip()
                if key == "f":
                    m.fmax = row.get("f", "").strip()
                    m.tau_fmax = row.get("tau", "").strip()
                elif key == "s":
                    m.smin = row.get("s", "").strip()
                    m.tau_smin = row.get("tau", "").strip()
    except Exception:
        pass
    return m


def parse_metrics_summary(path: Path) -> dict[str, str]:
    """Read scalar metrics from metrics_summary.csv (metric,ns,score)."""
    result: dict[str, str] = {}
    try:
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                metric = (row.get("metric") or "").strip()
                score = (row.get("score") or "").strip()
                if metric and score:
                    result[metric] = score
    except Exception:
        pass
    return result


def load_slice(slice_dir: Path) -> SliceMetrics:
    m = parse_metrics_best(slice_dir / "metrics_best.csv")
    summary = parse_metrics_summary(slice_dir / "metrics_summary.csv")
    m.aupr = summary.get("aupr", "")
    m.aupr_w = summary.get("aupr_w", "")
    m.aupr_term_macro = summary.get("aupr_term_macro", "")
    return m


def scan_run(run_dir: Path, split: str) -> dict[tuple[str, str], SliceMetrics]:
    """Returns {(slice_name, ASPECT): SliceMetrics} for all non-empty slices."""
    data: dict[tuple[str, str], SliceMetrics] = {}
    split_dir = run_dir / split
    if not split_dir.is_dir():
        print(f"warning: split dir not found: {split_dir}", file=sys.stderr)
        return data
    for aspect_dir in sorted(split_dir.iterdir()):
        if not aspect_dir.is_dir():
            continue
        aspect = aspect_dir.name.upper()
        for slice_dir in sorted(aspect_dir.iterdir()):
            if not slice_dir.is_dir():
                continue
            m = load_slice(slice_dir)
            if not m.fmax and not m.aupr:
                continue  # empty slice (no GO terms at that depth/frequency)
            data[(slice_dir.name, aspect)] = m
    return data


# --------------------------------------------------------------------------- #
# Table building
# --------------------------------------------------------------------------- #

def build_rows(
    left: dict[tuple[str, str], SliceMetrics],
    right: dict[tuple[str, str], SliceMetrics],
) -> list[CompRow]:
    keys = sorted(
        set(left) | set(right),
        key=lambda k: (
            SLICE_ORDER.get(k[0], 99),
            k[0],
            ASPECT_ORDER.get(k[1], 99),
        ),
    )
    rows = []
    for slice_name, aspect in keys:
        lm = left.get((slice_name, aspect), SliceMetrics())
        rm = right.get((slice_name, aspect), SliceMetrics())
        rows.append(CompRow(
            slice=slice_name,
            aspect=aspect,
            left_fmax=_safe(lm.fmax),
            right_fmax=_safe(rm.fmax),
            delta_fmax=_delta(lm.fmax, rm.fmax),
            left_smin=_safe(lm.smin),
            right_smin=_safe(rm.smin),
            delta_smin=_delta(lm.smin, rm.smin),
            left_aupr=_safe(lm.aupr),
            right_aupr=_safe(rm.aupr),
            delta_aupr=_delta(lm.aupr, rm.aupr),
            left_aupr_w=_safe(lm.aupr_w),
            right_aupr_w=_safe(rm.aupr_w),
            delta_aupr_w=_delta(lm.aupr_w, rm.aupr_w),
            left_aupr_tm=_safe(lm.aupr_term_macro),
            right_aupr_tm=_safe(rm.aupr_term_macro),
            delta_aupr_tm=_delta(lm.aupr_term_macro, rm.aupr_term_macro),
            left_tau_fmax=_safe(lm.tau_fmax),
            right_tau_fmax=_safe(rm.tau_fmax),
            left_tau_smin=_safe(lm.tau_smin),
            right_tau_smin=_safe(rm.tau_smin),
        ))
    return rows


# (attr, header_template) — {L}/{R} are substituted with labels
COLUMNS: list[tuple[str, str]] = [
    ("slice",        "slice"),
    ("aspect",       "aspect"),
    ("left_fmax",    "{L}_fmax"),
    ("right_fmax",   "{R}_fmax"),
    ("delta_fmax",   "Δfmax"),
    ("left_smin",    "{L}_smin"),
    ("right_smin",   "{R}_smin"),
    ("delta_smin",   "Δsmin"),
    ("left_aupr",    "{L}_aupr"),
    ("right_aupr",   "{R}_aupr"),
    ("delta_aupr",   "Δaupr"),
    ("left_aupr_w",  "{L}_aupr_w"),
    ("right_aupr_w", "{R}_aupr_w"),
    ("delta_aupr_w", "Δaupr_w"),
    ("left_aupr_tm", "{L}_aupr_tm"),
    ("right_aupr_tm","{R}_aupr_tm"),
    ("delta_aupr_tm","Δaupr_tm"),
    ("left_tau_fmax", "{L}_τf"),
    ("right_tau_fmax","{R}_τf"),
    ("left_tau_smin", "{L}_τs"),
    ("right_tau_smin","{R}_τs"),
]


def _headers(left_label: str, right_label: str) -> list[str]:
    return [
        h.replace("{L}", left_label).replace("{R}", right_label)
        for _, h in COLUMNS
    ]


def format_table(rows: list[CompRow], left_label: str, right_label: str) -> str:
    headers = _headers(left_label, right_label)
    widths = [len(h) for h in headers]
    for row in rows:
        for i, (attr, _) in enumerate(COLUMNS):
            widths[i] = max(widths[i], len(str(getattr(row, attr))))

    def line(values: list[str]) -> str:
        return "  ".join(v.ljust(w) for v, w in zip(values, widths))

    sep = line(["-" * w for w in widths])
    body = [line([str(getattr(row, attr)) for attr, _ in COLUMNS]) for row in rows]
    return "\n".join([line(headers), sep, *body])


def write_csv(path: Path, rows: list[CompRow], left_label: str, right_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(_headers(left_label, right_label))
        for row in rows:
            writer.writerow([str(getattr(row, attr)) for attr, _ in COLUMNS])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--left-dir",    required=True, help="First run result directory.")
    p.add_argument("--right-dir",   required=True, help="Second run result directory.")
    p.add_argument("--left-label",  default="left",  help="Short label for the left run.")
    p.add_argument("--right-label", default="right", help="Short label for the right run.")
    p.add_argument("--split",       default="test",  help="Split to compare: val or test (default: test).")
    p.add_argument("--output-csv",  default=None,    help="Optional path to save comparison as CSV.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    left_dir  = Path(args.left_dir)
    right_dir = Path(args.right_dir)

    left_data  = scan_run(left_dir,  args.split)
    right_data = scan_run(right_dir, args.split)

    if not left_data and not right_data:
        print("No results found in either directory.", file=sys.stderr)
        return 1

    rows = build_rows(left_data, right_data)
    if not rows:
        print("No comparison rows found.", file=sys.stderr)
        return 1

    print(f"split : {args.split}")
    print(f"left  : {left_dir}  [{args.left_label}]")
    print(f"right : {right_dir}  [{args.right_label}]")
    print()
    print(format_table(rows, args.left_label, args.right_label))

    if args.output_csv:
        write_csv(Path(args.output_csv), rows, args.left_label, args.right_label)
        print(f"\nSaved to {args.output_csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
