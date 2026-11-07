"""Stage the PDBch train and test structures as <uid>.pdb symlinks for the structural-novelty search.

PDBch structure files are named <PDB-CHAIN>_<row>.pdb (e.g. 154L-A_1.pdb); dataset uids are normalised (154l_A).
Writes $OUT/struct_novelty/{train,test}/<uid>.pdb. Chains without a structure file are skipped (4 train, 1 test)."""
import os

from paths import OUT, PDBCH_DIR
from profuse.data.io.pdbch import normalize_pdbch_uid

pdb_dir = (PDBCH_DIR / "pdb").resolve()
by_raw = {}
for f in os.listdir(pdb_dir):
    if f.endswith(".pdb"):
        by_raw.setdefault(f[:-4].rsplit("_", 1)[0], f)
for split, name in [("train", "nrPDB-GO_train.txt"), ("test", "nrPDB-GO_test.txt")]:
    dst = OUT / "struct_novelty" / split
    dst.mkdir(parents=True, exist_ok=True)
    n = miss = 0
    for raw in (l.strip() for l in open(PDBCH_DIR / name) if l.strip()):
        f = by_raw.get(raw)
        if f is None:
            miss += 1
            continue
        link = dst / f"{normalize_pdbch_uid(raw)}.pdb"
        if not link.exists():
            os.symlink(pdb_dir / f, link)
        n += 1
    print(split, "staged", n, "missing structure", miss)
