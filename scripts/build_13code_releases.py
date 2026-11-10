"""Build the final profuse-cafa5 releases: validation and test sets under the CAFA 5 evidence rule.

The temporal split decides NK/LK and the evaluation annotations from experimental evidence. The earlier releases
used 8 codes (EXP IDA IPI IMP IGI IEP TAS IC) to pick each protein's target aspects, but wrote the protein's whole
newer-snapshot record into val/test (also aspects it already had, and high-throughput-only terms). CAFA 5 counts 13
codes (the 8 plus HTP HDA HMP HGI HEP) both as prior knowledge and as new annotations (De Paolis Kaluza et al. 2026,
Appendix B.2 / Table A1). Here val/test keep only the rows of each protein's target aspects under the 13-code rule;
the rows themselves are the earlier ones (on the target aspects they equal a regenerated 13-code split exactly).

Target aspects come from `profuse create-split temporal --exp-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP`
on the rebuilt GOA 2022-11-17 / 2023-07-12 / 2023-12-04 snapshots: its val.txt and test.txt are the --flags inputs
(experiments/paper_reproduction.md, Section 2.1).

* Train files, IA.txt and the GO files are unchanged.
* Test (same in every release): rows of the unrestricted test set whose (protein, aspect) is a 13-code test target.
  Proteins without a target aspect leave the test set; the 13-code targets of 2 proteins that are in the train
  split are not added. Metadata (test.txt NK/LK columns, test.csv LK / NK_* columns) follow the 13-code rule.
* Validation: the temporal validation set (profuse-cafa5, -L-min10, -L-min50) is filtered the same way with the
  13-code validation targets. The *_tv releases use a random / sequence-similarity validation split of the training
  proteins, which is kept.

Run from the repo root: python scripts/build_13code_releases.py
  --src    data/releases_unrestricted/staging   unrestricted releases (scripts/build_label_variant_releases.py)
  --flags  data/releases_final/_work/flags_13code   val.txt and test.txt of the 13-code temporal split
  --out    data/releases_final                  writes staging/<name>/, <name>.zip, SHA256SUMS, stats.json
  --release NAME (repeatable) builds only those releases.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from profuse.dataset_release import collect_release_files

ASP = ("MFO", "BPO", "CCO")
NAMES = ["profuse-cafa5", "profuse-cafa5-L-min10", "profuse-cafa5-L-min50",
         "profuse-cafa5-L-min10_random_tv", "profuse-cafa5-L-min10_seqsim_s30_tv"]
TEMPORAL_VAL = {"profuse-cafa5", "profuse-cafa5-L-min10", "profuse-cafa5-L-min50"}


def targets(flags, split):
    """uid -> {'NK': set(aspects), 'LK': set(aspects)} under the 13-code rule."""
    t = pd.read_csv(flags / f"{split}.txt", keep_default_na=False)
    p = "three_way_temporal"
    return {r["uid"]: {c: {a for a in ASP if str(r[f"{p}_{c.lower()}_aspects_{a}"]) == "True"} for c in ("NK", "LK")}
            for _, r in t.iterrows()}


def filter_ann(src, dst, tgt):
    ann = pd.read_csv(src, sep="\t", keep_default_na=False)
    keys = {(u, a) for u, g in tgt.items() for a in g["NK"] | g["LK"]}
    keep = ann[[k in keys for k in zip(ann.EntryID, ann.aspect)]]
    keep.to_csv(dst, sep="\t", index=False)
    return set(keep.EntryID), keep


def filter_fasta(src, dst, ids):
    with open(src) as f, open(dst, "w") as out:
        on = False
        for line in f:
            if line.startswith(">"):
                on = line[1:].split()[0] in ids
            if on:
                out.write(line)


def update_meta_txt(src, dst, ids, tgt):
    first = open(src).readline()
    if not first.startswith("uid,"):                       # plain id list (min10 export)
        Path(dst).write_text("".join(u + "\n" for u in (l.strip() for l in open(src)) if u in ids))
        return
    m = pd.read_csv(src, keep_default_na=False)
    m = m[m.uid.isin(ids)].copy()
    nk = m.uid.map(lambda u: bool(tgt[u]["NK"])); lk = m.uid.map(lambda u: bool(tgt[u]["LK"]))
    assert not (nk & lk).any()
    m["temporal_is_nk"], m["temporal_is_lk"] = nk.map(str), lk.map(str)
    for c in ("NK", "LK"):
        for a in ASP:
            m[f"temporal_{c.lower()}_aspects_{a}"] = m.uid.map(lambda u: str(a in tgt[u][c]))
    if "temporal_similarity_stratified_category" in m:
        old = m["temporal_similarity_stratified_category"]
        assert not (nk & (old == "LK")).any(), "an LK protein cannot become NK when more codes count as knowledge"
        m["temporal_similarity_stratified_category"] = old.where(nk, "LK")
        m["temporal_similarity_stratified_is_nk"], m["temporal_similarity_stratified_is_lk"] = nk.map(str), lk.map(str)
    m.to_csv(dst, index=False)


def update_manifest(src, dst, ids, tgt):
    m = pd.read_csv(src)
    m = m[m.uid.isin(ids)].copy()
    nk = m.uid.map(lambda u: bool(tgt[u]["NK"]))
    m["LK"] = m.uid.map(lambda u: bool(tgt[u]["LK"]))
    for c in ("NK_easy", "NK_hard", "NK_intermediate", "NK_remote"):
        m[c] = m[c].astype(bool) & nk
    m.to_csv(dst, index=False)


def stats(ann, tgt):
    s = {"proteins": int(ann.EntryID.nunique()), "annotations": int(len(ann))}
    for c in ("NK", "LK", "all"):
        for a in ASP + ("all",):
            keys = {(u, x) for u, g in tgt.items() for x in (g["NK"] | g["LK"] if c == "all" else g[c])
                    if (a == "all" or x == a)}
            sub = ann[[k in keys for k in zip(ann.EntryID, ann.aspect)]]
            s[f"{c}_{a}"] = [int(sub.EntryID.nunique()), int(len(sub))]
    return s


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=Path("data/releases_unrestricted/staging"))
    parser.add_argument("--flags", type=Path, default=Path("data/releases_final/_work/flags_13code"))
    parser.add_argument("--out", type=Path, default=Path("data/releases_final"))
    parser.add_argument("--release", action="append", choices=NAMES, default=None,
                        help="build only this release (repeatable)")
    args = parser.parse_args()
    SRC, FLAGS, OUT = args.src.resolve(), args.flags.resolve(), args.out.resolve()
    names = [n for n in NAMES if args.release is None or n in args.release]

    tv, tt = targets(FLAGS, "val"), targets(FLAGS, "test")
    stage = OUT / "staging"
    sums, allstats = [], {}
    for name in names:
        src, dst = SRC / name, stage / name
        shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
        for f in src.iterdir():                     # train, IA, GO files (and val for the *_tv releases)
            if not f.name.startswith(("test", "val")) or (f.name.startswith("val") and name not in TEMPORAL_VAL):
                shutil.copy(f, dst / f.name)
        st = {}
        ids, ann = filter_ann(src / "test_annotations.tsv", dst / "test_annotations.tsv", tt)
        filter_fasta(src / "test_sequences.fasta", dst / "test_sequences.fasta", ids)
        update_meta_txt(src / "test.txt", dst / "test.txt", ids, tt)
        update_manifest(src / "test.csv", dst / "test.csv", ids, tt)
        st["test"] = stats(ann, {u: tt[u] for u in ids})
        if name in TEMPORAL_VAL:
            vids, vann = filter_ann(src / "val_annotations.tsv", dst / "val_annotations.tsv", tv)
            filter_fasta(src / "val_sequences.fasta", dst / "val_sequences.fasta", vids)
            update_meta_txt(src / "val.txt", dst / "val.txt", vids, tv)
            st["val"] = stats(vann, {u: tv[u] for u in vids})
        else:
            v = pd.read_csv(dst / "val_annotations.tsv", sep="\t", keep_default_na=False)
            st["val"] = {"proteins": int(v.EntryID.nunique()), "annotations": int(len(v))}
        t = pd.read_csv(dst / "train_annotations.tsv", sep="\t", keep_default_na=False)
        st["train"] = {"proteins": int(t.EntryID.nunique()), "annotations": int(len(t))}
        allstats[name] = st
        files = collect_release_files(dst, require_test_csv=True) + [dst / "IA.txt"]
        zpath = OUT / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, arcname=f"{name}/{f.name}")
        sums.append(f"{sha256(zpath)}  {zpath.name}")
        print(f"{name}: train {st['train']['proteins']:,} / val {st['val']['proteins']:,} / test {st['test']['proteins']:,} "
              f"proteins; {len(files)} files -> {zpath.name}")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (OUT / "stats.json").write_text(json.dumps(allstats, indent=1))


if __name__ == "__main__":
    main()
