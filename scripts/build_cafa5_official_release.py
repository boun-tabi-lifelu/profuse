"""Package the official CAFA 5 No-/Limited-knowledge ground truth (Zenodo 10.5281/zenodo.20186533, CC BY 4.0) in the
profuse benchmark layout, as <out>/staging/cafa5-official-nklk and its zip.

Files written (test split only; models are trained on a profuse-cafa5 release):
  test_annotations.tsv   EntryID, term, aspect: eval_terms_{no_knowledge,limited}_2025_03.tsv without the three roots
  test_sequences.fasta   CAFA 5 target sequences (Kaggle testsuperset.fasta)
  test.txt               NK/LK flags per protein and aspect (column names as in the profuse-cafa5 test.txt)
  test.csv               subset manifest: NK, LK, profuse_train_overlap_{MFO,BPO,CCO}
  IA.txt                 official IA_t0.tsv
  go-basic.obo           official GO 2023-01-01 (the same file as in profuse-cafa5)
  toi.txt                official toi_2025_03.tsv
  non_toi_terms.txt      non-obsolete go-basic terms outside toi, one per line. Pass them to
                         `profuse evaluate --exclude-terms "$(paste -sd, non_toi_terms.txt)"`

Run from the repo root (defaults are repository-relative):
  python scripts/build_cafa5_official_release.py \
    --zenodo cafa5_eval_zenodo/full_evaluation \
    --targets-fasta "data/benchmarks/cafa5/Test(Targets)/testsuperset.fasta" \
    --profuse-release data/releases_final/staging/profuse-cafa5 --out data/releases_final
Also writes <out>/cafa5-official-nklk.stats.json. The zip has fixed timestamps, so a rebuild is byte-identical.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

NAME = "cafa5-official-nklk"
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}
ASPECTS = ("MFO", "BPO", "CCO")


def live_go_terms(obo):
    """IDs of the non-obsolete [Term] stanzas."""
    terms, cur, obsolete, in_term = set(), None, False, False
    for line in list(open(obo)) + ["[Term]\n"]:
        line = line.strip()
        if line.startswith("["):
            if in_term and cur and not obsolete:
                terms.add(cur)
            in_term, cur, obsolete = line == "[Term]", None, False
        elif in_term and line.startswith("id: "):
            cur = line[4:]
        elif in_term and line == "is_obsolete: true":
            obsolete = True
    return terms


def read_fasta(path):
    seqs, cur = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            cur = line[1:].split()[0]
            seqs[cur] = []
        elif cur is not None:
            seqs[cur].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zenodo", type=Path, default=Path("cafa5_eval_zenodo/full_evaluation"),
                        help="full_evaluation/ of Zenodo 10.5281/zenodo.20186533")
    parser.add_argument("--targets-fasta", type=Path, default=Path("data/benchmarks/cafa5/Test(Targets)/testsuperset.fasta"),
                        help="CAFA 5 target sequences (Kaggle CAFA 5 data, Test (Targets)/testsuperset.fasta)")
    parser.add_argument("--profuse-release", type=Path, default=Path("data/releases_final/staging/profuse-cafa5"),
                        help="profuse-cafa5 release whose train_annotations.tsv gives the training overlap flags")
    parser.add_argument("--out", type=Path, default=Path("data/releases_final"))
    args = parser.parse_args()
    ZEN, FASTA, PROFUSE, OUT = args.zenodo, args.targets_fasta, args.profuse_release, args.out

    d = OUT / "staging" / NAME
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)

    parts = []
    for setting, label in (("no_knowledge", "NK"), ("limited", "LK")):
        g = pd.read_csv(ZEN / f"eval_terms_{setting}_2025_03.tsv", sep="\t")
        g["setting"] = label
        parts.append(g)
    raw = pd.concat(parts, ignore_index=True)
    gt = raw[~raw.term.isin(ROOTS)]
    assert not gt.duplicated(["EntryID", "term", "aspect"]).any()
    assert gt.groupby("EntryID").setting.nunique().max() == 1
    gt[["EntryID", "term", "aspect"]].sort_values(["EntryID", "aspect", "term"]).to_csv(
        d / "test_annotations.tsv", sep="\t", index=False)

    pa = gt[["EntryID", "aspect", "setting"]].drop_duplicates()
    ids = sorted(pa.EntryID.unique())
    seqs = read_fasta(FASTA)
    with open(d / "test_sequences.fasta", "w") as f:
        for u in ids:
            f.write(f">{u}\n{seqs[u]}\n")

    setting = pa.drop_duplicates("EntryID").set_index("EntryID").setting
    has = set(zip(pa.EntryID, pa.aspect))
    train = pd.read_csv(PROFUSE / "train_annotations.tsv", sep="\t", usecols=["EntryID", "aspect"]).drop_duplicates()
    train_pa = set(zip(train.EntryID, train.aspect))

    txt = pd.DataFrame({"uid": ids})
    txt["temporal_is_lk"] = txt.uid.map(setting).eq("LK")
    txt["temporal_is_nk"] = txt.uid.map(setting).eq("NK")
    for kind, flag in (("lk", "temporal_is_lk"), ("nk", "temporal_is_nk")):
        for a in ("CCO", "MFO", "BPO"):
            txt[f"temporal_{kind}_aspects_{a}"] = [bool(f) and (u, a) in has for u, f in zip(txt.uid, txt[flag])]
    txt.to_csv(d / "test.txt", index=False)

    csv = pd.DataFrame({"uid": ids, "NK": txt.temporal_is_nk, "LK": txt.temporal_is_lk})
    for a in ASPECTS:
        csv[f"profuse_train_overlap_{a}"] = [(u, a) in has and (u, a) in train_pa for u in ids]
    csv.to_csv(d / "test.csv", index=False)

    shutil.copyfile(ZEN / "IA_t0.tsv", d / "IA.txt")
    shutil.copyfile(ZEN / "go-basic.obo", d / "go-basic.obo")
    shutil.copyfile(ZEN / "toi_2025_03.tsv", d / "toi.txt")
    toi = set(pd.read_csv(ZEN / "toi_2025_03.tsv", header=None)[0])
    (d / "non_toi_terms.txt").write_text("\n".join(sorted(live_go_terms(ZEN / "go-basic.obo") - toi)) + "\n")

    # stats
    stats = {"proteins": len(ids), "annotations": len(gt),
             "dropped_root_rows": int(raw.term.isin(ROOTS).sum()),
             "proteins_dropped_root_only": sorted(set(raw.EntryID) - set(gt.EntryID)),
             "pairs_dropped_root_only": sorted(f"{u}:{a}" for u, a in set(zip(raw.EntryID, raw.aspect)) - has)}
    for s in ("NK", "LK"):
        g = gt[gt.setting == s]
        stats[s] = {"proteins": int(g.EntryID.nunique()), "annotations": len(g),
                    **{a: {"proteins": int(g[g.aspect == a].EntryID.nunique()), "annotations": int((g.aspect == a).sum())}
                       for a in ASPECTS},
                    "profuse_train_overlap_pairs": {a: int(csv.loc[csv[s], f"profuse_train_overlap_{a}"].sum())
                                                    for a in ASPECTS}}
    stats["non_toi_rows"] = int((~gt.term.isin(toi)).sum())

    z = OUT / f"{NAME}.zip"
    # Fixed timestamps and modes, so that a rebuild gives a byte-identical archive.
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(d.iterdir()):
            info = zipfile.ZipInfo(f"{NAME}/{p.name}", date_time=(2026, 11, 5, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())
    stats["sha256"] = hashlib.sha256(z.read_bytes()).hexdigest()
    (OUT / f"{NAME}.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "proteins_dropped_root_only"}, indent=1))


if __name__ == "__main__":
    main()
