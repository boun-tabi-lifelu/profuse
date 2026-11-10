#!/usr/bin/env python3
"""Write one CAFA-evaluator input file (an "entry") from per-aspect profuse prediction CSVs.

The format of the paper's official CAFA 5 scoring (outputs/cafa5_nklk/make_cafa_inputs.py): the BPO, CCO and MFO
predictions of one entry concatenated into a single tab-separated file without header,
protein<TAB>GO term<TAB>score, keeping scores >= 0.001 (the lowest threshold cafaeval evaluates with
-th_step 0.001, so the cut changes no metric). Alignment baselines were first restricted to the label space of the
benchmark's models (--label-map, a go_terms_to_ids.json per aspect), as the paper's min10 baseline files are.

usage:
  python experiments/scripts/paper/make_cafaeval_inputs.py --out cafa_inputs/<entry>.tsv \
      --pred BPO=<BPO.csv> --pred CCO=<CCO.csv> --pred MFO=<MFO.csv> \
      [--label-map BPO=<go_terms_to_ids.json> --label-map CCO=... --label-map MFO=...]
Put one file per entry in a directory and pass that directory to cafaeval (experiments/paper_reproduction.md, Section 9).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ASPECTS = ("BPO", "CCO", "MFO")
MIN_SCORE = 0.001


def aspect_map(items, what):
    out = {}
    for item in items or []:
        aspect, _, path = item.partition("=")
        if aspect not in ASPECTS or not path:
            raise SystemExit(f"{what} expects ASPECT=PATH with ASPECT in {ASPECTS}, got {item!r}")
        out[aspect] = Path(path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, help="ASPECT=predictions CSV (all three aspects)")
    ap.add_argument("--label-map", action="append", help="ASPECT=go_terms_to_ids.json: keep only these terms")
    ap.add_argument("--out", required=True, type=Path, help="output TSV (one entry)")
    args = ap.parse_args()

    preds = aspect_map(args.pred, "--pred")
    if set(preds) != set(ASPECTS):
        raise SystemExit(f"--pred needs all of {ASPECTS}; got {sorted(preds)}")
    vocab = {a: set(json.load(open(p))) for a, p in aspect_map(args.label_map, "--label-map").items()}

    frames = []
    for a in ASPECTS:
        df = pd.read_csv(preds[a], usecols=["protein_id", "go_term_id", "score"])
        if a in vocab:
            df = df[df.go_term_id.isin(vocab[a])]
        frames.append(df)
    df = pd.concat(frames)
    df = df[df.score >= MIN_SCORE]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["protein_id", "go_term_id", "score"]].to_csv(args.out, sep="\t", header=False, index=False)
    print(f"{args.out}: {len(df):,} rows, {df.protein_id.nunique()} proteins")


if __name__ == "__main__":
    main()
