#!/usr/bin/env python3
"""Seed ensemble of prediction files: the mean score per (protein_id, go_term_id).

The paper's seed-ensemble convention: concatenate the seed files, sum the score
of each (protein_id, go_term_id) pair and divide by the number of files, so a
pair missing from a seed file counts as 0. Also used for the cross-model means
of the CAFA 5 stacking (one file per model; see experiments/paper_reproduction.md, Seed ensembles).

usage: python experiments/scripts/paper/seed_ensemble.py --out ENSEMBLE.csv SEED1.csv SEED2.csv ...
Inputs and output are profuse prediction CSVs (protein_id, go_term_id, score).
"""
import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+", type=Path, help="prediction CSVs, one per seed (or model)")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    args = ap.parse_args()

    frames = [pd.read_csv(p, usecols=["protein_id", "go_term_id", "score"]) for p in args.predictions]
    mean = pd.concat(frames).groupby(["protein_id", "go_term_id"], as_index=False)["score"].sum()
    mean["score"] /= len(frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mean.to_csv(args.out, index=False)
    print(f"{len(frames)} files -> {args.out}: {len(mean):,} rows, {mean.protein_id.nunique()} proteins")


if __name__ == "__main__":
    main()
