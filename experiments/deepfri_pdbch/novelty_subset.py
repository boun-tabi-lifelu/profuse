"""Structural-novelty subset of the PDBch test set: chains whose best Foldseek hit among all training chains has a TM-score
normalised by the test chain (qtmscore) below 0.5; chains with a structure but no hit count as novel. Search settings of
the Foldseek baseline (k=300, E-value 1e-3, sensitivity 9.5). Adds struct_tm50 to the scoring manifest, so run
`score.py prep` first. PDBch: 667 of 3,416 test chains, 421 of them without any hit."""
import os
import subprocess
from pathlib import Path

import pandas as pd

from profuse.data.io.pdbch import normalize_pdbch_uid

ROOT = Path(os.environ.get("PROFUSE_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("DEEPFRI_OUT", ROOT / "outputs/deepfri_pdbch_seeds"))
PDBCH = Path(os.environ.get("PDBCH_DIR", ROOT / "data/benchmarks_dep/PDBch"))
FOLDSEEK = os.environ.get("FOLDSEEK", "foldseek")
W = OUT / "struct_novelty"

# <uid>.pdb links: PDBch structure files are named <PDB-CHAIN>_<row>.pdb
pdb = (PDBCH / "pdb").resolve()
files = {}
for f in os.listdir(pdb):
    if f.endswith(".pdb"):
        files.setdefault(f[:-4].rsplit("_", 1)[0], f)
for split in ("train", "test"):
    (W / split).mkdir(parents=True, exist_ok=True)
    for raw in (l.strip() for l in open(PDBCH / f"nrPDB-GO_{split}.txt") if l.strip()):
        link = W / split / f"{normalize_pdbch_uid(raw)}.pdb"
        if raw in files and not link.exists():
            link.symlink_to(pdb / files[raw])

hits = W / "hits_k300.m8"
if not hits.exists():
    if not (W / "train_db.dbtype").exists():
        subprocess.run([FOLDSEEK, "createdb", "train", "train_db", "--threads", "16"], cwd=W, check=True,
                       capture_output=True)
    subprocess.run([FOLDSEEK, "easy-search", "test", "train_db", hits.name, "tmp_k300", "-s", "9.5", "--max-seqs", "310",
                    "-e", "1e-3", "--threads", "24", "--format-output",
                    "query,target,pident,alntmscore,qtmscore,ttmscore,evalue"], cwd=W, check=True, capture_output=True)
h = pd.read_csv(hits, sep="\t", header=None, names=["q", "t", "pident", "alntm", "qtm", "ttm", "evalue"])
best = h[h.q != h.t].groupby("q").qtm.max()

manifest = OUT / "scoring" / "test_manifest.csv"
m = pd.read_csv(manifest).drop(columns=["struct_tm50"], errors="ignore")
has_structure = m.uid.map(lambda u: (W / "test" / f"{u}.pdb").exists())  # 5jm5_A has none: not searched
m["struct_tm50"] = has_structure & (m.uid.map(best).fillna(0.0) < 0.5)
m.to_csv(manifest, index=False)
print("struct_tm50:", int(m.struct_tm50.sum()), "of", len(m),
      "| without a hit:", int((has_structure & ~m.uid.isin(best.index)).sum()))
