"""Shared paths for the DeepFRI PDBch experiment scripts. Every value can be overridden from the environment."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PROFUSE_ROOT", HERE.parents[1]))
OUT = Path(os.environ.get("DEEPFRI_OUT", ROOT / "outputs" / "deepfri_pdbch_seeds"))  # logs, scoring inputs, scores
PY = os.environ.get("PY", sys.executable)
# Checkout whose evaluator scores the predictions (the paper tables used main @ fd86240).
CODE = os.environ.get("PROFUSE_CODE", str(ROOT))
# PDBch with the graph cache and no go-basic.obo beside it (the loader then does not propagate labels).
PDBCH_DIR = Path(os.environ.get("PDBCH_DIR", ROOT / "data" / "benchmarks_dep" / "PDBch"))
# GO release of PDBch in the paper (appendix/training.tex): release.geneontology.org/2019-11-01/ontology/go-basic.obo
GO_OBO = Path(os.environ.get("GO_OBO", ROOT / "data" / "raw" / "go" / "2019-11-01" / "go-basic.obo"))
ESM_DIR = Path(os.environ.get("ESM_DIR", ROOT / "data" / "embeddings" / "pdb_esm1b"))
SCORING = OUT / "scoring"
