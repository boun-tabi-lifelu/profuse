#!/usr/bin/env python3
"""Test-only copy of a profuse-cafa5 benchmark directory for predicting the full test set.

The dataset loader renames a protein that is in both the validation and the test split to <id>_1, so those test
proteins would not match the ground truth. This copy keeps the test annotations, restores the original FASTA IDs
(<id>_1 -> <id>) and drops the validation split. The loader needs a training split, so the first 200 training
proteins are included; they are not used. The paper's predictions read such a copy
(outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test, built from data/benchmarks/profuse-cafa5 with the code of
experiments/cafa3_cafa5_drift.md on branch experiments/paper-writeups-and-release-builders, which this script repeats).

usage: python experiments/scripts/paper/make_infer_dataset.py data/benchmarks/profuse-cafa5 data/infer/profuse-cafa5-test
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="profuse-cafa5 benchmark directory (train/val/test annotations and FASTA)")
    ap.add_argument("out", type=Path, help="output directory")
    args = ap.parse_args()
    src, D = args.src, args.out

    D.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "test_annotations.tsv", D)
    full = set(pd.read_csv(src / "test_annotations.tsv", sep="\t").EntryID)
    with open(D / "test_sequences.fasta", "w") as out:  # restore X_1 -> X
        for line in open(src / "test_sequences.fasta"):
            if line.startswith(">"):
                pid = line[1:].split()[0]
                if pid not in full and pid.endswith("_1") and pid[:-2] in full:
                    line = ">" + pid[:-2] + line[1 + len(pid):]
            out.write(line)
    tr = pd.read_csv(src / "train_annotations.tsv", sep="\t")
    keep = set(list(dict.fromkeys(tr.EntryID))[:200])
    tr[tr.EntryID.isin(keep)].to_csv(D / "train_annotations.tsv", sep="\t", index=False)
    with open(D / "train_sequences.fasta", "w") as out:
        write = False
        for line in open(src / "train_sequences.fasta"):
            if line.startswith(">"):
                write = line[1:].split()[0] in keep
            if write:
                out.write(line)
    print(f"wrote {D}")


if __name__ == "__main__":
    main()
