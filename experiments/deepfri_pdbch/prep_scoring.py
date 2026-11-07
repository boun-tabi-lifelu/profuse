"""Scoring inputs for PDBch, from the unpropagated DeepFRI annotation file (PDBCH_DIR/nrPDB-GO_annot.tsv), in $OUT/scoring:
  test_annotations.tsv   EntryID/term/aspect for the 3,416 listed test chains (the evaluator propagates, as for the
                         main tables of the paper)
  train_annotations.tsv  same for the training chains
  IA_pdbch_train.txt     IA from the propagated training annotations, GO 2019-11-01 (the PDBch release of the paper),
                         is_a + part_of, no orphans
  test_manifest.csv      uid, seq_30 (nrPDB-GO_test.csv "<30%": sequence identity below 30% to training) and, if
                         data/benchmarks/pdbch_struct_subsets/test.csv exists, the old struct_40 subset (best Foldseek
                         hit identity < 40%). make_novelty_subset.py adds struct_tm50, the subset used in the paper."""
import csv

import pandas as pd

from paths import GO_OBO, PDBCH_DIR, ROOT, SCORING
from profuse.data.goontology import GOOntology, IACalculator
from profuse.data.io.pdbch import normalize_pdbch_uid

SCORING.mkdir(parents=True, exist_ok=True)
lines = (PDBCH_DIR / "nrPDB-GO_annot.tsv").read_text().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("### PDB-chain"))
rows = list(csv.DictReader(lines[start:], delimiter="\t"))
cols = {}
for c in rows[0]:
    for asp, key in (("MFO", "molecular_function"), ("BPO", "biological_process"), ("CCO", "cellular_component")):
        if key in c:
            cols[asp] = c
ann = {}
for r in rows:
    raw = r["### PDB-chain"].strip()
    ann[raw] = [(t.strip(), asp) for asp, c in cols.items() for t in (r[c] or "").split(",") if t.strip()]


def write(split_file, out):
    ids = [l.strip() for l in open(PDBCH_DIR / split_file) if l.strip()]
    df = pd.DataFrame([(normalize_pdbch_uid(i), t, a) for i in ids for t, a in ann.get(i, [])],
                      columns=["EntryID", "term", "aspect"])
    df.to_csv(out, sep="\t", index=False)
    print(out.name, "chains listed", len(ids), "annotated", df.EntryID.nunique(), "rows", len(df),
          df.groupby("aspect").EntryID.nunique().to_dict())


write("nrPDB-GO_test.txt", SCORING / "test_annotations.tsv")
write("nrPDB-GO_train.txt", SCORING / "train_annotations.tsv")

m = pd.read_csv(PDBCH_DIR / "nrPDB-GO_test.csv")
man = pd.DataFrame({"uid": m["PDB-chain"].map(normalize_pdbch_uid), "seq_30": m["<30%"].astype(int).astype(bool)})
old = ROOT / "data/benchmarks/pdbch_struct_subsets/test.csv"
if old.exists():
    man = man.merge(pd.read_csv(old)[["uid", "struct_40"]], on="uid", how="left")
    man["struct_40"] = man["struct_40"].fillna(False).astype(bool)  # 5jm5_A has no structure file
man.to_csv(SCORING / "test_manifest.csv", index=False)
print("manifest", len(man), {c: int(man[c].sum()) for c in man.columns if c != "uid"})

onto = GOOntology(valid_rel=("is_a", "part_of"), allow_orphans=False).load(obo_file=GO_OBO)
calc = IACalculator(ontology=onto)
ia = calc.compute_ia_from_file(SCORING / "train_annotations.tsv", propagate=True)
calc.save_ia_file(ia, SCORING / "IA_pdbch_train.txt")
print("IA terms", len(ia))
