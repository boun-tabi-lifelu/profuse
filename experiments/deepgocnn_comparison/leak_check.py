#!/usr/bin/env python
"""Size and impact of the min50 vocabulary leak (Issue A1).

profuse-cafa3-l-min50 kept terms with >= 50 proteins counted on train + test.
This script:
  1. lists the terms whose *train-only* support is < 50 (the leaked terms);
  2. writes a GT directory for a train-only vocabulary (min50 GT minus leaked terms);
  3. writes copies of prediction CSVs with the leaked outputs removed.
The heads are independent sigmoids, so removing units leaves the other scores
unchanged. Evaluate the outputs with `profuse benchmark run` (see README).
"""

import json
import os
from pathlib import Path

import click as ck
import pandas as pd

ASPECTS = ["MFO", "BPO", "CCO"]
LINK = ["train_annotations.tsv", "train_sequences.fasta", "train.txt", "test_sequences.fasta",
        "test.txt", "test.csv", "go.obo"]


@ck.command()
@ck.option("--min50-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--pred", "preds", multiple=True, required=True,
           help="NAME=CSV_PREFIX; CSVs are <CSV_PREFIX>_<ASPECT>.csv")
def main(min50_dir, out_dir, preds):
    min50_dir = min50_dir.resolve()
    gt = out_dir / "gt_trainonly"
    gt.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(min50_dir / "train_annotations.tsv", sep="\t")
    te = pd.read_csv(min50_dir / "test_annotations.tsv", sep="\t")
    leaked, stats = {}, {}
    for a in ASPECTS:
        sup = tr[tr.aspect == a].groupby("term").EntryID.nunique()
        leaked[a] = sorted(sup[sup < 50].index)
        hit = te[(te.aspect == a) & te.term.isin(leaked[a])]
        stats[a] = dict(vocab=int(len(sup)), leaked_terms=len(leaked[a]),
                        train_only_vocab=int(len(sup) - len(leaked[a])),
                        leaked_min_train_support=int(sup[leaked[a]].min()) if leaked[a] else None,
                        test_pairs_with_leaked=int(len(hit)),
                        test_pairs_total=int((te.aspect == a).sum()),
                        test_proteins_touched=int(hit.EntryID.nunique()),
                        test_proteins_total=int(te[te.aspect == a].EntryID.nunique()))
    all_leaked = set(sum(leaked.values(), []))
    te[~te.term.isin(all_leaked)].to_csv(gt / "test_annotations.tsv", sep="\t", index=False)
    for f in LINK:
        dst = gt / f
        if not dst.exists():
            os.symlink(min50_dir / f, dst)
    (gt / "val.txt").write_text("")
    (gt / "val_sequences.fasta").write_text("")
    (gt / "val_annotations.tsv").write_text("EntryID\tterm\taspect\n")
    for spec in preds:
        name, prefix = spec.split("=", 1)
        for a in ASPECTS:
            p = pd.read_csv(f"{prefix}_{a}.csv")
            p[~p.go_term_id.isin(all_leaked)].to_csv(out_dir / f"{name}_noleak_{a}.csv", index=False)
    (out_dir / "leaked_terms.json").write_text(json.dumps(leaked, indent=1))
    (out_dir / "leak_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
