#!/usr/bin/env python
"""Format bridges between DeepGOPlus pickles and profuse split-style datasets / predictions.

Subcommands
-----------
profuse-to-dgp    profuse split dataset dir -> train_data.pkl / test_data.pkl / terms.pkl
dgp-to-profuse    DeepGOPlus pickles -> profuse split dataset dir (labels kept verbatim)
preds-to-csv      predictions.pkl (+ terms.pkl) -> profuse long CSV per aspect
csv-to-preds      profuse per-aspect prediction CSVs -> predictions.pkl (+ terms.pkl)
"""

import json
import shutil
from collections import defaultdict
from pathlib import Path

import click as ck
import numpy as np
import pandas as pd

from compare_datasets import NS2ASPECT, ROOTS, load_obo, read_fasta

ASPECTS = ["MFO", "BPO", "CCO"]


def _aspect_of(ont, alt):
    def f(t):
        c = t if t in ont else alt.get(t)
        return NS2ASPECT.get(ont[c]["ns"]) if c else None
    return f


@ck.group()
def cli():
    pass


@cli.command("profuse-to-dgp")
@ck.option("--profuse-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--include-val/--no-include-val", default=True,
           help="merge val into train (DeepGOPlus makes its own 90/10 split)")
def profuse_to_dgp(profuse_dir, out_dir, include_val):
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train"] + (["val"] if include_val else [])

    def build(split_names):
        annots, seqs, order = defaultdict(set), {}, []
        for s in split_names:
            ann_path = profuse_dir / f"{s}_annotations.tsv"
            if not ann_path.exists() or ann_path.stat().st_size < 30:
                continue
            ann = pd.read_csv(ann_path, sep="\t")
            for p, t in zip(ann.EntryID.values, ann.term.values):
                annots[p].add(t)
            seqs.update(read_fasta(profuse_dir / f"{s}_sequences.fasta"))
            order += [x.strip() for x in open(profuse_dir / f"{s}.txt") if x.strip()]
        order = [p for p in dict.fromkeys(order) if p in seqs]
        return pd.DataFrame({"proteins": order, "sequences": [seqs[p] for p in order],
                             "annotations": [annots.get(p, set()) for p in order]})

    train_df = build(splits)
    test_df = build(["test"])
    train_ann = pd.read_csv(profuse_dir / "train_annotations.tsv", sep="\t")
    terms = []
    for a in ASPECTS:
        terms += sorted(set(train_ann.term[train_ann.aspect == a]))
    train_df.to_pickle(out_dir / "train_data.pkl")
    test_df.to_pickle(out_dir / "test_data.pkl")
    pd.DataFrame({"terms": terms}).to_pickle(out_dir / "terms.pkl")
    for obo in ["go.obo"]:
        if (profuse_dir / obo).exists():
            shutil.copy(profuse_dir / obo, out_dir / obo)
    info = dict(n_train=len(train_df), n_test=len(test_df), n_terms=len(terms),
                n_train_without_labels=int((train_df.annotations.map(len) == 0).sum()),
                n_test_without_labels=int((test_df.annotations.map(len) == 0).sum()))
    (out_dir / "conversion.json").write_text(json.dumps(info, indent=1))
    print(info)


@cli.command("dgp-to-profuse")
@ck.option("--dgp-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--test-csv", default=None, type=ck.Path(path_type=Path),
           help="profuse test.csv subset manifest to copy (test proteins are identical)")
@ck.option("--restrict-train-to-terms", is_flag=True,
           help="keep only terms.pkl terms (DeepGOPlus label space) in both splits; for training dirs")
def dgp_to_profuse(dgp_dir, out_dir, test_csv, restrict_train_to_terms):
    out_dir.mkdir(parents=True, exist_ok=True)
    ont, alt = load_obo(dgp_dir / "go.obo")
    aspect = _aspect_of(ont, alt)
    vocab = set(pd.read_pickle(dgp_dir / "terms.pkl")["terms"]) if restrict_train_to_terms else None
    for split, fname in [("train", "train_data.pkl"), ("test", "test_data.pkl")]:
        df = pd.read_pickle(dgp_dir / fname)
        rows = []
        for p, ts in zip(df.proteins.values, df.annotations.values):
            if vocab is not None:
                ts = ts & vocab
            for t in sorted(ts):
                a = aspect(t)
                if a is not None and t != ROOTS[a]:
                    rows.append((p, t, a))
        pd.DataFrame(rows, columns=["EntryID", "term", "aspect"]).to_csv(
            out_dir / f"{split}_annotations.tsv", sep="\t", index=False)
        with open(out_dir / f"{split}_sequences.fasta", "w") as f:
            for p, s in zip(df.proteins.values, df.sequences.values):
                f.write(f">{p}\n{s}\n")
        (out_dir / f"{split}.txt").write_text("\n".join(df.proteins.values) + "\n")
    for split in ["val"]:
        pd.DataFrame(columns=["EntryID", "term", "aspect"]).to_csv(
            out_dir / f"{split}_annotations.tsv", sep="\t", index=False)
        (out_dir / f"{split}_sequences.fasta").write_text("")
        (out_dir / f"{split}.txt").write_text("")
    shutil.copy(dgp_dir / "go.obo", out_dir / "go.obo")
    if test_csv:
        shutil.copy(test_csv, out_dir / "test.csv")
    print("wrote", out_dir)


@cli.command("preds-to-csv")
@ck.option("--preds-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--terms-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--go-obo", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--prefix", default="predictions")
def preds_to_csv(preds_pkl, terms_pkl, go_obo, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    ont, alt = load_obo(go_obo)
    aspect = _aspect_of(ont, alt)
    df = pd.read_pickle(preds_pkl)
    terms = np.array(pd.read_pickle(terms_pkl)["terms"].values)
    P = np.stack(df.preds.values).astype(np.float32)
    prots = np.array(df.proteins.values)
    asp = np.array([aspect(t) for t in terms])
    for a in ASPECTS:
        cols = np.where(asp == a)[0]
        cols = cols[terms[cols] != ROOTS[a]]
        path = out_dir / f"{prefix}_{a}.csv"
        with open(path, "w") as f:
            f.write("protein_id,go_term_id,score\n")
            sub = P[:, cols]
            tl = terms[cols]
            for i, p in enumerate(prots):
                f.write("".join(f"{p},{t},{s:.6g}\n" for t, s in zip(tl, sub[i])))
        (out_dir / f"{prefix}_{a}.go_terms_to_ids.json").write_text(
            json.dumps({t: j for j, t in enumerate(tl)}))
        print(a, len(cols), "terms ->", path)


@cli.command("csv-to-preds")
@ck.option("--csv", "csvs", multiple=True, required=True, type=ck.Path(path_type=Path),
           help="one or more profuse long prediction CSVs (e.g. one per aspect)")
@ck.option("--test-data-pkl", required=True, type=ck.Path(path_type=Path),
           help="test pickle providing protein order and annotations")
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
def csv_to_preds(csvs, test_data_pkl, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_pickle(test_data_pkl)
    prot_idx = {p: i for i, p in enumerate(test_df.proteins.values)}
    frames = [pd.read_csv(c) for c in csvs]
    pred = pd.concat(frames, ignore_index=True)
    pred.columns = ["protein_id", "go_term_id", "score"]
    pred = pred[pred.protein_id.isin(prot_idx)]
    terms = list(dict.fromkeys(pred.go_term_id.values))
    t_idx = {t: j for j, t in enumerate(terms)}
    P = np.zeros((len(test_df), len(terms)), dtype=np.float32)
    P[pred.protein_id.map(prot_idx).values, pred.go_term_id.map(t_idx).values] = pred.score.values
    out = test_df.copy()
    out["preds"] = list(P)
    out.to_pickle(out_dir / "predictions.pkl")
    pd.DataFrame({"terms": terms}).to_pickle(out_dir / "terms.pkl")
    covered = pred.protein_id.nunique()
    print(dict(n_terms=len(terms), n_proteins_with_preds=covered, n_test=len(test_df)))


@cli.command("raw-to-dgp")
@ck.option("--dgp-dir", required=True, type=ck.Path(path_type=Path),
           help="extracted data-cafa.tar.gz (raw CAFA3 leaves + pickles for sequences)")
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--rels", default="is_a,part_of")
@ck.option("--same-namespace/--any-namespace", default=True)
def raw_to_dgp(dgp_dir, out_dir, rels, same_namespace):
    """Re-propagate the raw CAFA3 leaves (no vocabulary restriction) into DGP pickles.

    With the defaults this reproduces profuse's propagation (is_a + part_of within
    the namespace) without the min50 label-space cut: the "unrestricted" GT.
    """
    from compare_datasets import Propagator
    out_dir.mkdir(parents=True, exist_ok=True)
    ont, alt = load_obo(dgp_dir / "go.obo")
    prop = Propagator(ont, alt, rels.split(","), same_namespace=same_namespace)
    raw_train = defaultdict(set)
    for line in open(dgp_dir / "CAFA3_training_data" / "uniprot_sprot_exp.txt"):
        p, t, _ = line.rstrip("\n").split("\t")
        raw_train[p].add(t)
    raw_test = defaultdict(set)
    for line in open(dgp_dir / "benchmark20171115" / "groundtruth" / "leafonly_all.txt"):
        p, t = line.split()[:2]
        raw_test[p].add(t)
    for fname, raw in [("train_data.pkl", raw_train), ("test_data.pkl", raw_test)]:
        df = pd.read_pickle(dgp_dir / fname)[["proteins", "sequences"]].copy()
        df["annotations"] = [prop.propagate(raw.get(p, set())) for p in df.proteins.values]
        df.to_pickle(out_dir / fname)
    shutil.copy(dgp_dir / "go.obo", out_dir / "go.obo")
    print("wrote", out_dir)


@cli.command("split-aspects")
@ck.option("--dgp-dir", required=True, type=ck.Path(path_type=Path),
           help="DGP-format dir with train_data.pkl, terms.pkl, go.obo")
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--keep-all-proteins", is_flag=True,
           help="keep proteins without terms in the aspect (default: drop them, like profuse)")
def split_aspects(dgp_dir, out_dir, keep_all_proteins):
    """Per-aspect vocabularies and training sets for one-model-per-aspect training."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ont, alt = load_obo(dgp_dir / "go.obo")
    aspect = _aspect_of(ont, alt)
    terms = list(pd.read_pickle(dgp_dir / "terms.pkl")["terms"].values)
    train = pd.read_pickle(dgp_dir / "train_data.pkl")
    info = {}
    for a in ASPECTS:
        ta = [t for t in terms if aspect(t) == a]
        tas = set(ta)
        keep = train.annotations.map(lambda s: bool(s & tas)) if not keep_all_proteins else \
            pd.Series(True, index=train.index)
        train[keep.values].to_pickle(out_dir / f"train_data_{a}.pkl")
        pd.DataFrame({"terms": ta}).to_pickle(out_dir / f"terms_{a}.pkl")
        info[a] = dict(terms=len(ta), train_proteins=int(keep.sum()))
    (out_dir / "split_aspects.json").write_text(json.dumps(info, indent=1))
    print(info)


@cli.command("merge-preds")
@ck.option("--part", "parts", multiple=True, required=True,
           help="PREDICTIONS_PKL:TERMS_PKL, one per aspect model")
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
def merge_preds(parts, out_dir):
    """Concatenate per-aspect prediction pickles (same test proteins) into one vector."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, terms, base = [], [], None
    for spec in parts:
        pkl, tpk = spec.split(":")
        df = pd.read_pickle(pkl)
        if base is None:
            base = df[["proteins", "sequences", "annotations"]].copy()
        assert (df.proteins.values == base.proteins.values).all(), "protein order differs"
        frames.append(np.stack(df.preds.values))
        terms += list(pd.read_pickle(tpk)["terms"].values)
    base["preds"] = list(np.concatenate(frames, axis=1))
    base.to_pickle(out_dir / "predictions.pkl")
    pd.DataFrame({"terms": terms}).to_pickle(out_dir / "terms.pkl")
    print(dict(n_terms=len(terms), n_proteins=len(base)))


@cli.command("swap-gt")
@ck.option("--preds-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--gt-pkl", required=True, type=ck.Path(path_type=Path),
           help="test pickle whose `annotations` become the ground truth")
@ck.option("--out-pkl", required=True, type=ck.Path(path_type=Path))
def swap_gt(preds_pkl, gt_pkl, out_pkl):
    """Pair a model's predictions with another dataset's test ground truth (by protein id)."""
    pred = pd.read_pickle(preds_pkl)
    gt = pd.read_pickle(gt_pkl)
    by_id = dict(zip(pred.proteins.values, pred.preds.values))
    missing = [p for p in gt.proteins.values if p not in by_id]
    assert not missing, f"{len(missing)} GT proteins have no predictions, e.g. {missing[:3]}"
    out = gt[["proteins", "sequences", "annotations"]].copy()
    out["preds"] = [by_id[p] for p in out.proteins.values]
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(out_pkl)


if __name__ == "__main__":
    cli()
