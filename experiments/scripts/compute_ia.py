#!/usr/bin/env python3
"""Compute an information accretion (IA) file from a benchmark's training data.

The IA is computed from the train and val annotations of the benchmark
(propagated over is_a and part_of; orphan terms allowed), as for
data/benchmarks/cafa3/IA_computed.txt.

Example:
    python experiments/scripts/compute_ia.py --benchmark data/benchmarks/cafa3
    python experiments/scripts/compute_ia.py --benchmark data/benchmarks/cafa3 \
        --go-obo data/benchmarks/cafa3/go.obo --output data/benchmarks/cafa3/IA_computed.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from profuse.evaluation.resource_resolution import compute_ia_from_dataset_records, load_dataset_for_ia


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", required=True, type=Path, help="Benchmark directory (e.g. data/benchmarks/cafa3).")
    parser.add_argument(
        "--go-obo",
        type=Path,
        default=None,
        help="GO OBO file (default: <benchmark>/go.obo; use go-basic.obo if that is what the benchmark has).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Output IA file (default: <benchmark>/IA_computed.txt)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bench = args.benchmark
    go_obo = args.go_obo or bench / "go.obo"
    output = args.output or bench / "IA_computed.txt"

    mgr = load_dataset_for_ia(dataset_ref=bench, go_obo_path=go_obo, download_if_missing=False)
    train_records = mgr.get_split_records("train") + mgr.get_split_records("val")
    out = compute_ia_from_dataset_records(
        records=train_records,
        go_obo_path=go_obo,
        valid_rel=("is_a", "part_of"),
        allow_orphans=True,
        output_path=output,
    )
    print(out)


if __name__ == "__main__":
    main()
