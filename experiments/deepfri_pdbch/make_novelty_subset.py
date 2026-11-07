"""Structural-novelty subset of the PDBch test set: chains whose best Foldseek hit among ALL training chains has a
query-normalised TM-score (qtmscore) below 0.5; chains with a structure but no hit count as novel (TM-score 0).
Chains without a structure file (5jm5_A) are not searched and not in the subset. 667 of 3,416 chains (421 without a hit).

It replaces the earlier "struct_40" subset (data/benchmarks/pdbch_struct_subsets, 1,379 chains), which the paper
described as TM-score < 0.4 but which is max Foldseek *sequence identity* < 40%: the structural-similarity split
(profuse/data/split.py) uses the Foldseek baseline's similarity_metric, which defaults to "pident".

Input: $OUT/struct_novelty/hits_k300.m8 (novelty_search.sh), $OUT/scoring/test_manifest.csv (prep_scoring.py).
Writes: test_manifest.csv (+ struct_tm50), scoring/test_annotations_struct_tm50.tsv, struct_novelty/test_novelty_k300.csv."""
import pandas as pd

from paths import OUT, SCORING

h = pd.read_csv(OUT / "struct_novelty/hits_k300.m8", sep="\t", header=None,
                names=["q", "t", "pident", "alntm", "qtm", "ttm", "evalue"])
h = h[h.q != h.t]
best = h.groupby("q").agg(max_qtm=("qtm", "max"), max_pid=("pident", "max"), n_hits=("t", "size"))
m = pd.read_csv(SCORING / "test_manifest.csv")
m = m.drop(columns=[c for c in m.columns if c == "struct_tm50"])
nov = m[["uid"]].merge(best, left_on="uid", right_index=True, how="left").fillna(
    {"max_qtm": 0.0, "max_pid": 0.0, "n_hits": 0})
nov["has_structure"] = nov.uid.map(lambda u: (OUT / "struct_novelty/test" / f"{u}.pdb").exists())
m["struct_tm50"] = ((nov.max_qtm < 0.5) & nov.has_structure).values
m.to_csv(SCORING / "test_manifest.csv", index=False)
nov.to_csv(OUT / "struct_novelty/test_novelty_k300.csv", index=False)
gt = pd.read_csv(SCORING / "test_annotations.tsv", sep="\t")
ids = set(m.loc[m.struct_tm50, "uid"])
gt[gt.EntryID.isin(ids)].to_csv(SCORING / "test_annotations_struct_tm50.tsv", sep="\t", index=False)
print("struct_tm50:", int(m.struct_tm50.sum()), "of", len(m),
      "| without a hit:", int(((nov.n_hits == 0) & nov.has_structure).sum()),
      "| GT chains:", gt[gt.EntryID.isin(ids)].EntryID.nunique())
