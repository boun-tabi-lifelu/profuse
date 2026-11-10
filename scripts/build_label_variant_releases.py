"""Build label-variant dataset releases under one of two test-set protocols.

    unrestricted  every release in a family (CAFA3, CAFA5) ships the full benchmark test
                  set, byte-identical across variants
    cut           each release's test annotations are the full test set restricted to its
                  training label space (the paper protocol); the other test files are shared

Train/val files are the same under both protocols. Run from the repo root:

    python scripts/build_label_variant_releases.py --protocol unrestricted
    python scripts/build_label_variant_releases.py --protocol cut

Inputs (defaults are repository-relative; see experiments/paper_reproduction.md, Section 2.1):
    --benchmarks        data/benchmarks: cafa3/, cafa5/, profuse-cafa5/, profuse-cafa3-l-min{10,50}[_*_tv]/, ...
    --earlier-releases  data/releases/staging: the earlier CAFA3 min10/min50 releases (train files, test FASTA/ids)
    --cafa5-min10-export  <work>/profuse-cafa5-l-min10_export: the split files exported from the min10 dataset.h5
    --cafa5-seq-manifest  outputs/baselines_lowhom/profuse-cafa5_test_full_trainvalref.csv: seq_* flags, 606 proteins

Outputs, for <protocol>:
    <out>/staging/<name>/   release contents            (out: data/releases_<protocol>)
    <out>/<name>.zip        archives (same layout as data/releases/)
    <out>/SHA256SUMS        checksums of the archives built by this call
    <work>/canonical_test_{cafa3,cafa5}/   the shared full test sets (work: data/releases_unrestricted/_work)

--release NAME (repeatable) builds only those releases.
"""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from profuse.dataset_release import collect_release_files

ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}


# ------------------------------------------------------------------ canonical test sets
def cafa3_test(dst: Path, B: Path, earlier: Path) -> None:
    """Full CAFA3 test set: leaf annotations propagated within aspect (is_a + part_of), roots excluded.

    The 145 leaf rows whose terms are absent from the 2016 GO release (empty aspect) are kept
    as-is, exactly as in the previous min10/min50 releases.
    """
    from profuse.data.goontology import GOOntology

    go = GOOntology(valid_rel=("is_a", "part_of"), allow_orphans=True).load(obo_file=B / "cafa3/go.obo", ia_file=None)
    leaf = pd.read_csv(B / "cafa3/test_annotations.tsv", sep="\t", keep_default_na=False)
    rows = []
    for (pid, asp), g in leaf[leaf.aspect != ""].groupby(["EntryID", "aspect"]):
        rows += [(pid, t, asp) for t in sorted(go.propagate_set(asp, g.term) - ROOTS)]
    prop = pd.DataFrame(rows, columns=["EntryID", "term", "aspect"])
    blank = leaf[leaf.aspect == ""][["EntryID", "term", "aspect"]]
    test = pd.concat([prop, blank]).drop_duplicates().sort_values(["EntryID", "aspect", "term"], kind="stable")
    # the cut files must be exactly this set restricted to their training vocabulary
    for mn in (10, 50):
        cut = pd.read_csv(B / f"profuse-cafa3-l-min{mn}/test_annotations.tsv", sep="\t", keep_default_na=False)
        voc = pd.read_csv(B / f"profuse-cafa3-l-min{mn}/train_annotations.tsv", sep="\t", keep_default_na=False)[["term", "aspect"]].drop_duplicates()
        restricted = pd.concat([test.merge(voc, on=["term", "aspect"]), blank])
        assert set(map(tuple, restricted.values)) == set(map(tuple, cut[["EntryID", "term", "aspect"]].values)), f"min{mn} cut != full ∩ vocab"
    test.to_csv(dst / "test_annotations.tsv", sep="\t", index=False)
    shutil.copy(earlier / "profuse-cafa3-L-min10/test_sequences.fasta", dst / "test_sequences.fasta")
    shutil.copy(earlier / "profuse-cafa3-L-min10/test.txt", dst / "test.txt")
    shutil.copy(B / "cafa3/test.csv", dst / "test.csv")
    shutil.copy(B / "cafa3/IA_computed.txt", dst / "IA.txt")
    shutil.copy(B / "cafa3/go.obo", dst / "go.obo")
    shutil.copy(B / "cafa3/go.obo", dst / "go-basic.obo")


def cafa5_test(dst: Path, B: Path, seq_manifest: Path) -> None:
    """Full profuse-cafa5 test set, with the 15 test FASTA/metadata IDs exported as X_1 restored to X."""
    src = B / "profuse-cafa5"
    ann = pd.read_csv(src / "test_annotations.tsv", sep="\t", keep_default_na=False)
    full = set(ann.EntryID)
    fix = lambda u: u[:-2] if (u not in full and u.endswith("_1") and u[:-2] in full) else u
    shutil.copy(src / "test_annotations.tsv", dst / "test_annotations.tsv")
    with open(dst / "test_sequences.fasta", "w") as out:
        for line in open(src / "test_sequences.fasta"):
            if line.startswith(">"):
                pid = line[1:].split()[0]
                line = ">" + fix(pid) + line[1 + len(pid):]
            out.write(line)
    meta = pd.read_csv(src / "test.txt", keep_default_na=False)
    meta["uid"] = meta.uid.map(fix)
    meta.to_csv(dst / "test.txt", index=False)
    manifest = pd.read_csv(src / "test.csv")
    manifest["uid"] = manifest.uid.map(fix)
    seq = pd.read_csv(seq_manifest)   # seq_* vs train+val, all 606
    manifest = manifest.merge(seq, on="uid", how="left", validate="one_to_one")
    assert manifest[seq.columns].notna().all().all() and set(manifest.uid) == full
    manifest.to_csv(dst / "test.csv", index=False)
    shutil.copy(B / "cafa5/IA.txt", dst / "IA.txt")
    shutil.copy(B / "cafa5/go-basic.obo", dst / "go-basic.obo")
    shutil.copy(B / "cafa5/go-basic.obo", dst / "go.obo")


# ------------------------------------------------------------------ releases: name -> (family, train/val source)
def releases(B: Path, earlier: Path, export: Path) -> dict:
    return {
        "profuse-cafa3-L-min10": ("cafa3", earlier / "profuse-cafa3-L-min10"),
        "profuse-cafa3-L-min50": ("cafa3", earlier / "profuse-cafa3-L-min50"),
        "profuse-cafa3-L-min10_random_tv": ("cafa3", B / "profuse-cafa3-l-min10_random_tv"),
        "profuse-cafa3-L-min10_seqsim_s30_tv": ("cafa3", B / "profuse-cafa3-l-min10_seqsim_s30_tv"),
        "profuse-cafa3-L-min50_random_tv": ("cafa3", B / "profuse-cafa3-l-min50_random_tv"),
        "profuse-cafa3-L-min50_seqsim_s30_tv": ("cafa3", B / "profuse-cafa3-l-min50_seqsim_s30_tv"),
        "profuse-cafa5": ("cafa5", B / "profuse-cafa5"),
        "profuse-cafa5-L-min10": ("cafa5", export),
        "profuse-cafa5-L-min50": ("cafa5", B / "profuse-cafa5-l-min50"),
        "profuse-cafa5-L-min10_random_tv": ("cafa5", B / "profuse-cafa5-l-min10_random_tv"),
        "profuse-cafa5-L-min10_seqsim_s30_tv": ("cafa5", B / "profuse-cafa5-l-min10_seqsim_tv"),
    }


# cut protocol: directory whose training annotations define each release's label space.
# Train/val repartitions inherit their parent's label space, as in the paper; the
# unfiltered profuse-cafa5 has no label-space cut and is not part of the cut releases.
def vocab(B: Path, export: Path) -> dict:
    return {
        "profuse-cafa3-L-min10": B / "profuse-cafa3-l-min10",
        "profuse-cafa3-L-min50": B / "profuse-cafa3-l-min50",
        "profuse-cafa3-L-min10_random_tv": B / "profuse-cafa3-l-min10",
        "profuse-cafa3-L-min10_seqsim_s30_tv": B / "profuse-cafa3-l-min10",
        "profuse-cafa3-L-min50_random_tv": B / "profuse-cafa3-l-min50",
        "profuse-cafa3-L-min50_seqsim_s30_tv": B / "profuse-cafa3-l-min50",
        "profuse-cafa5-L-min10": export,
        "profuse-cafa5-L-min50": B / "profuse-cafa5-l-min50",
        "profuse-cafa5-L-min10_random_tv": export,
        "profuse-cafa5-L-min10_seqsim_s30_tv": export,
    }


# earlier cut test files the restriction must reproduce exactly (CAFA5 min10 is not listed:
# its dataset.h5 test split lost 15 proteins whose test FASTA IDs were exported as X_1)
def previous_cut(B: Path) -> dict:
    return {B / f"profuse-{d}": B / f"profuse-{d}/test_annotations.tsv"
            for d in ("cafa3-l-min10", "cafa3-l-min50", "cafa5-l-min50")}


def cut_to_vocab(full_tsv: Path, vocab_dir: Path, dst_tsv: Path, prev: dict) -> None:
    """Restrict the full test annotations to the training label space of vocab_dir.

    Rows with an empty aspect (CAFA3 terms missing from the 2016 GO release) are kept,
    as in the earlier cut releases.
    """
    full = pd.read_csv(full_tsv, sep="\t", keep_default_na=False)
    voc = pd.read_csv(vocab_dir / "train_annotations.tsv", sep="\t", keep_default_na=False)[["term", "aspect"]].drop_duplicates()
    keep = full.merge(voc.assign(_in_vocab=True), on=["term", "aspect"], how="left")._in_vocab.fillna(False).to_numpy() | (full.aspect == "").to_numpy()
    cut = full[keep]
    if vocab_dir in prev:
        old = pd.read_csv(prev[vocab_dir], sep="\t", keep_default_na=False)
        rows = lambda df: set(map(tuple, df[["EntryID", "term", "aspect"]].values))
        assert rows(cut) == rows(old), f"cut of {vocab_dir.name} differs from its earlier test file"
    cut.to_csv(dst_tsv, sep="\t", index=False)


def copy_train_val(src: Path, dst: Path) -> None:
    for split in ("train", "val"):
        files = {s: src / f"{split}{s}" for s in ("_annotations.tsv", "_sequences.fasta", ".txt")}
        if split == "val" and not files["_annotations.tsv"].exists():
            continue
        a = pd.read_csv(files["_annotations.tsv"], sep="\t", keep_default_na=False)
        if a.term.isin(ROOTS).any():          # only the HDF5 export carries root terms
            a = a[~a.term.isin(ROOTS)]
            a.to_csv(dst / f"{split}_annotations.tsv", sep="\t", index=False)
        else:
            shutil.copy(files["_annotations.tsv"], dst / f"{split}_annotations.tsv")
        shutil.copy(files["_sequences.fasta"], dst / f"{split}_sequences.fasta")
        if files[".txt"].exists():
            shutil.copy(files[".txt"], dst / f"{split}.txt")
        else:                                  # id list, as in the other releases
            ids = [l[1:].split()[0] for l in open(files["_sequences.fasta"]) if l.startswith(">")]
            (dst / f"{split}.txt").write_text("".join(i + "\n" for i in ids))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", choices=["unrestricted", "cut"], required=True)
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--earlier-releases", type=Path, default=Path("data/releases/staging"))
    parser.add_argument("--work", type=Path, default=Path("data/releases_unrestricted/_work"),
                        help="shared work directory: canonical test sets (written), CAFA5 min10 export (read)")
    parser.add_argument("--cafa5-min10-export", type=Path, default=None,
                        help="default: <work>/profuse-cafa5-l-min10_export")
    parser.add_argument("--cafa5-seq-manifest", type=Path,
                        default=Path("outputs/baselines_lowhom/profuse-cafa5_test_full_trainvalref.csv"))
    parser.add_argument("--out", type=Path, default=None, help="default: data/releases_<protocol>")
    parser.add_argument("--release", action="append", default=None, help="build only this release (repeatable)")
    args = parser.parse_args()
    protocol = args.protocol
    B, earlier, work = args.benchmarks.resolve(), args.earlier_releases.resolve(), args.work.resolve()
    export = (args.cafa5_min10_export or work / "profuse-cafa5-l-min10_export").resolve()
    OUT = (args.out or Path(f"data/releases_{protocol}")).resolve()
    STAGE = OUT / "staging"
    RELEASES, VOCAB, PREV = releases(B, earlier, export), vocab(B, export), previous_cut(B)
    names = [n for n in RELEASES if args.release is None or n in args.release]
    unknown = set(args.release or ()) - set(RELEASES)
    assert not unknown, f"unknown release(s): {sorted(unknown)}"

    canon = {}
    for fam, fn in (("cafa3", lambda d: cafa3_test(d, B, earlier)),
                    ("cafa5", lambda d: cafa5_test(d, B, args.cafa5_seq_manifest.resolve()))):
        if not any(RELEASES[n][0] == fam for n in names):
            continue
        d = work / f"canonical_test_{fam}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        fn(d)
        canon[fam] = d
    sums = []
    for name in names:
        fam, src = RELEASES[name]
        if protocol == "cut" and name not in VOCAB:
            continue
        dst = STAGE / name
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        copy_train_val(src, dst)
        for f in canon[fam].iterdir():
            shutil.copy(f, dst / f.name)
        if protocol == "cut":
            cut_to_vocab(canon[fam] / "test_annotations.tsv", VOCAB[name], dst / "test_annotations.tsv", PREV)
        files = collect_release_files(dst, require_test_csv=True) + [dst / "IA.txt"]
        zpath = OUT / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, arcname=f"{name}/{f.name}")
        sums.append(f"{sha256(zpath)}  {zpath.name}")
        print(f"{name}: {len(files)} files -> {zpath.name}")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
