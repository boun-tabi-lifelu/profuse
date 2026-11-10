#!/usr/bin/env python3
"""Scoring inputs of the PDBch tables: ground truth, IA, subset manifest and subset ground truths.

Two steps, run in this order (profuse environment, repository root):

  inputs   from the unpropagated DeepFRI annotation file of PDBch (the evaluator propagates):
             test_annotations.tsv   EntryID/term/aspect of the 3,416 chains of nrPDB-GO_test.txt
             train_annotations.tsv  the same for the training chains (nrPDB-GO_train.txt)
             IA_pdbch_train.txt     IA from the propagated training annotations, GO 2019-11-01 (is_a + part_of,
                                    no orphans)
             test_manifest.csv      uid,seq_30 (the "<30%" column of nrPDB-GO_test.csv: sequence identity < 30%)
             test_annotations_seq_30.tsv   the test ground truth restricted to the seq_30 chains
  novelty  the structural-novelty subset struct_tm50: test chains whose best Foldseek hit among all training chains
           has a TM-score normalised by the test chain (qtmscore) below 0.5; chains with a structure but no hit count
           as novel (TM-score 0), the one test chain without a structure file (5jm5_A) is left out. Search settings of
           the Foldseek baseline (k=300 -> --max-seqs 310, E-value 1e-3, sensitivity 9.5). Stages <uid>.pdb links of
           the train and test structures in WORK/{train,test}, runs foldseek createdb + easy-search there
           (WORK/hits_k300.m8), adds struct_tm50 to test_manifest.csv and writes test_annotations_struct_tm50.tsv
           and WORK/test_novelty_k300.csv.

Ported from the paper's scripts in outputs/deepfri_pdbch_seeds (main checkout, not in the repository):
prep_scoring.py (inputs), struct_novelty/run_k300.sh and make_novelty_subset.py (novelty; the structure links were
staged by an inline command recorded in the session log, repeated here). Only the hard-coded paths became arguments,
and the old struct_40 manifest column (best Foldseek hit sequence identity < 40%, read from
data/benchmarks/pdbch_struct_subsets/test.csv; not a view of the paper) is not written. test_annotations_seq_30.tsv
was written for the separate seq_30 runs of the paper (subset_jobs.py); no file records its builder, and the rule here
(score.py `views` on branch experiments/deepfri-pdbch-structural-novelty, a52cf97) rebuilds it byte for byte.

usage:
  python experiments/scripts/paper/build_pdbch_scoring.py inputs  [--pdbch DIR] [--go-obo OBO] [--out DIR]
  python experiments/scripts/paper/build_pdbch_scoring.py novelty [--pdbch DIR] [--out DIR] [--work DIR] [--foldseek EXE]
"""
import argparse
import csv
import os
import subprocess
from pathlib import Path

import pandas as pd

from profuse.data.io.pdbch import normalize_pdbch_uid

ASPECT_COLS = (("MFO", "molecular_function"), ("BPO", "biological_process"), ("CCO", "cellular_component"))


def read_annotations(pdbch: Path) -> dict:
    """raw PDB-chain id -> [(GO term, aspect)] from nrPDB-GO_annot.tsv (unpropagated)."""
    lines = (pdbch / "nrPDB-GO_annot.tsv").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("### PDB-chain"))
    rows = list(csv.DictReader(lines[start:], delimiter="\t"))
    cols = {}
    for c in rows[0]:
        for asp, key in ASPECT_COLS:
            if key in c:
                cols[asp] = c
    return {r["### PDB-chain"].strip(): [(t.strip(), asp) for asp, c in cols.items()
                                         for t in (r[c] or "").split(",") if t.strip()] for r in rows}


def write_split(pdbch: Path, ann: dict, split_file: str, out: Path) -> None:
    ids = [line.strip() for line in open(pdbch / split_file) if line.strip()]
    df = pd.DataFrame([(normalize_pdbch_uid(i), t, a) for i in ids for t, a in ann.get(i, [])],
                      columns=["EntryID", "term", "aspect"])
    df.to_csv(out, sep="\t", index=False)
    print(out.name, "chains listed", len(ids), "annotated", df.EntryID.nunique(), "rows", len(df),
          df.groupby("aspect").EntryID.nunique().to_dict(), flush=True)


def subset_gt(out: Path, view: str) -> None:
    m = pd.read_csv(out / "test_manifest.csv")
    gt = pd.read_csv(out / "test_annotations.tsv", sep="\t")
    ids = set(m.loc[m[view].astype(bool), "uid"])
    sub = gt[gt.EntryID.isin(ids)]
    sub.to_csv(out / f"test_annotations_{view}.tsv", sep="\t", index=False)
    print(f"test_annotations_{view}.tsv: {len(ids)} chains in the subset, {sub.EntryID.nunique()} with ground truth",
          flush=True)


def inputs(args) -> None:
    from profuse.data.goontology import GOOntology, IACalculator

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ann = read_annotations(args.pdbch)
    write_split(args.pdbch, ann, "nrPDB-GO_test.txt", out / "test_annotations.tsv")
    write_split(args.pdbch, ann, "nrPDB-GO_train.txt", out / "train_annotations.tsv")

    m = pd.read_csv(args.pdbch / "nrPDB-GO_test.csv")
    man = pd.DataFrame({"uid": m["PDB-chain"].map(normalize_pdbch_uid), "seq_30": m["<30%"].astype(int).astype(bool)})
    man.to_csv(out / "test_manifest.csv", index=False)
    print("manifest", len(man), "seq_30", int(man.seq_30.sum()), flush=True)
    subset_gt(out, "seq_30")

    onto = GOOntology(valid_rel=("is_a", "part_of"), allow_orphans=False).load(obo_file=args.go_obo)
    calc = IACalculator(ontology=onto)
    ia = calc.compute_ia_from_file(out / "train_annotations.tsv", propagate=True)
    calc.save_ia_file(ia, out / "IA_pdbch_train.txt")
    print("IA terms", len(ia), flush=True)


def novelty(args) -> None:
    out, W = args.out, (args.work or args.out / "struct_novelty")
    manifest = out / "test_manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found: run the `inputs` step first")

    # <uid>.pdb links: PDBch structure files are named <PDB-CHAIN>_<row>.pdb (e.g. 154L-A_1.pdb -> 154l_A.pdb)
    pdb = (args.pdbch / "pdb").resolve()
    files = {}
    for f in os.listdir(pdb):
        if f.endswith(".pdb"):
            files.setdefault(f[:-4].rsplit("_", 1)[0], f)
    for split in ("train", "test"):
        (W / split).mkdir(parents=True, exist_ok=True)
        n = miss = 0
        for raw in (line.strip() for line in open(args.pdbch / f"nrPDB-GO_{split}.txt") if line.strip()):
            if raw not in files:
                miss += 1
                continue
            link = W / split / f"{normalize_pdbch_uid(raw)}.pdb"
            if not link.exists():
                link.symlink_to(pdb / files[raw])
            n += 1
        print(split, "staged", n, "missing structure", miss, flush=True)

    hits = W / "hits_k300.m8"
    if not hits.exists():
        fs = [args.foldseek]
        if not (W / "train_db.dbtype").exists():
            with open(W / "createdb.log", "w") as log:
                subprocess.run(fs + ["createdb", "train", "train_db", "--threads", str(args.threads)], cwd=W,
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        with open(W / "search_k300.log", "w") as log:
            subprocess.run(fs + ["easy-search", "test", "train_db", hits.name, "tmp_k300", "-s", "9.5",
                                 "--max-seqs", "310", "-e", "1e-3", "--threads", str(args.threads), "--format-output",
                                 "query,target,pident,alntmscore,qtmscore,ttmscore,evalue"],
                           cwd=W, check=True, stdout=log, stderr=subprocess.STDOUT)

    h = pd.read_csv(hits, sep="\t", header=None, names=["q", "t", "pident", "alntm", "qtm", "ttm", "evalue"])
    h = h[h.q != h.t]
    best = h.groupby("q").agg(max_qtm=("qtm", "max"), max_pid=("pident", "max"), n_hits=("t", "size"))
    m = pd.read_csv(manifest).drop(columns=["struct_tm50"], errors="ignore")
    nov = m[["uid"]].merge(best, left_on="uid", right_index=True, how="left").fillna(
        {"max_qtm": 0.0, "max_pid": 0.0, "n_hits": 0})
    # a chain without a structure file was not searched: no structural similarity defined -> not in the subset
    nov["has_structure"] = nov.uid.map(lambda u: (W / "test" / f"{u}.pdb").exists())
    m["struct_tm50"] = ((nov.max_qtm < 0.5) & nov.has_structure).values
    m.to_csv(manifest, index=False)
    nov.to_csv(W / "test_novelty_k300.csv", index=False)
    print("struct_tm50:", int(m.struct_tm50.sum()), "of", len(m), "| no hit:", int((nov.n_hits == 0).sum()),
          "| with seq_30:", int((m.struct_tm50 & m.seq_30).sum()), flush=True)
    subset_gt(out, "struct_tm50")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["inputs", "novelty"])
    ap.add_argument("--pdbch", type=Path, default=Path("data/benchmarks_dep/PDBch"),
                    help="PDBch directory (nrPDB-GO_annot.tsv, nrPDB-GO_{train,test}.txt, nrPDB-GO_test.csv, pdb/)")
    ap.add_argument("--go-obo", type=Path, default=Path("data/raw/go/2019-11-01/go-basic.obo"),
                    help="GO release for the IA (https://release.geneontology.org/2019-11-01/ontology/go-basic.obo)")
    ap.add_argument("--out", type=Path, default=Path("pdbch_scoring"), help="output directory of the scoring inputs")
    ap.add_argument("--work", type=Path, default=None,
                    help="novelty: structure links, Foldseek database and hits (default OUT/struct_novelty)")
    ap.add_argument("--foldseek", default=os.environ.get("FOLDSEEK", "foldseek"), help="Foldseek executable")
    ap.add_argument("--threads", type=int, default=24, help="novelty: Foldseek threads (the paper: 16 createdb, "
                    "24 search; other counts give the same hits in another row order)")
    args = ap.parse_args()
    inputs(args) if args.step == "inputs" else novelty(args)


if __name__ == "__main__":
    main()
