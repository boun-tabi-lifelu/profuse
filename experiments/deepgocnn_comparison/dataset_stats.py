#!/usr/bin/env python
"""Descriptive statistics of the three CAFA3 label sets used in the comparison.

Label sets (all on the same proteins):
  dgp           DeepGOPlus pickles (all relations, cross-namespace, roots kept)
  unrestricted  raw CAFA3 leaves, is_a+part_of within namespace (profuse `cafa3`)
  min50         unrestricted cut to the min50 vocabulary (profuse-cafa3-l-min50)

Per label set x split x aspect: proteins, terms, (protein, term) pairs, labels per
protein (mean / median / max), terms by support bucket. Per split: sequence
statistics. Also the relation-by-relation propagation ablation on the *training*
leaves (the test-side ablation is in propagation_ablation.py).
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click as ck
import numpy as np
import pandas as pd

from compare_datasets import ROOTS, Propagator, by_aspect, load_obo
from propagation_ablation import STEPS

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")


def label_stats(annots, ont):
    out = {}
    for a, v in by_aspect(annots, ont).items():
        sizes = np.array([len(s) for s in v.values()]) if v else np.array([0])
        support = Counter(t for s in v.values() for t in s)
        out[a] = dict(proteins=len(v), terms=len(support), pairs=int(sizes.sum()),
                      labels_mean=round(float(sizes.mean()), 2),
                      labels_median=float(np.median(sizes)), labels_max=int(sizes.max()),
                      terms_support_lt10=sum(n < 10 for n in support.values()),
                      terms_support_10_49=sum(10 <= n < 50 for n in support.values()),
                      terms_support_ge50=sum(n >= 50 for n in support.values()))
    return out


def seq_stats(seqs):
    lens = np.array([len(s) for s in seqs])
    nonstd = Counter(c for s in seqs for c in s if c not in STANDARD)
    return dict(n=len(seqs), len_mean=round(float(lens.mean()), 1), len_median=float(np.median(lens)),
                len_max=int(lens.max()), len_gt1000=int((lens > 1000).sum()),
                len_gt2000=int((lens > 2000).sum()),
                proteins_with_nonstandard=int(sum(any(c not in STANDARD for c in s) for s in seqs)),
                nonstandard_counts=dict(nonstd.most_common()))


@ck.command()
@ck.option("--dgp-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--unrestricted-dir", required=True, type=ck.Path(path_type=Path),
           help="output of convert_formats.py raw-to-dgp")
@ck.option("--min50-dir", required=True, type=ck.Path(path_type=Path),
           help="output of convert_formats.py profuse-to-dgp")
@ck.option("--out-json", required=True, type=ck.Path(path_type=Path))
def main(dgp_dir, unrestricted_dir, min50_dir, out_json):
    ont, alt = load_obo(dgp_dir / "go.obo")
    res = {"labels": {}, "sequences": {}, "train_propagation_ablation": []}
    for name, d in [("dgp", dgp_dir), ("unrestricted", unrestricted_dir), ("min50", min50_dir)]:
        res["labels"][name] = {}
        for split in ["train", "test"]:
            df = pd.read_pickle(d / f"{split}_data.pkl")
            res["labels"][name][split] = label_stats(dict(zip(df.proteins, df.annotations)), ont)
            if name == "dgp":
                res["sequences"][split] = seq_stats(list(df.sequences.values))
    # sequences of the profuse release (should be identical to DeepGOPlus for shared ids)
    for split in ["train", "test"]:
        df = pd.read_pickle(min50_dir / f"{split}_data.pkl")
        res["sequences"][f"profuse_{split}"] = seq_stats(list(df.sequences.values))

    raw = defaultdict(set)
    for line in open(dgp_dir / "CAFA3_training_data" / "uniprot_sprot_exp.txt"):
        p, t, _ = line.rstrip("\n").split("\t")
        raw[p].add(t)
    train_ids = set(pd.read_pickle(dgp_dir / "train_data.pkl").proteins)
    raw = {p: s for p, s in raw.items() if p in train_ids}
    res["raw_train_leaf_pairs"] = sum(map(len, raw.values()))
    for name, rels, same_ns in STEPS:
        prop = Propagator(ont, alt, rels, same_namespace=same_ns)
        v = by_aspect({p: prop.propagate(ls) for p, ls in raw.items()}, ont)
        res["train_propagation_ablation"].append(
            {"step": name, **{a: dict(proteins=len(v[a]), pairs=sum(map(len, v[a].values())))
                              for a in ROOTS}})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
