"""ESM-1b residue memmap for deepfri_esm: build it from the shards in data/embeddings/pdb_esm1b (~138 GB, ~35 min), then
re-key its index from PDBch file keys (154L-A_1) to dataset uids (154l_A). Without the re-keying every lookup misses,
ResidueMemmapStore returns empty embeddings with only a warning, and the model trains on all-zero node features.
The shards pad each protein to the longest sequence of its embedding batch; StructGNN never reads the padding rows."""
import json
import os
import re
import shutil
from pathlib import Path

from profuse.data.io.pdbch import normalize_pdbch_uid
from profuse.features.residue_store import ResidueMemmapStore

ROOT = Path(os.environ.get("PROFUSE_ROOT", Path(__file__).resolve().parents[2]))
E = Path(os.environ.get("ESM_DIR", ROOT / "data/embeddings/pdb_esm1b"))
d, index = E / "memmap", E / "memmap" / "embeddings_index.json"
if not index.exists():
    ResidueMemmapStore.build_from_shards(manifest_path=E / "manifest.json", out_dir=d, base_name="embeddings")
m = json.load(open(index))
if all(re.fullmatch(r"[^_]+-[^_]+_\d+", k) for k in m["index"]):  # still keyed by file keys (154L-A_1)
    shutil.copy2(index, d / "embeddings_index.filekey.json")
    uids = {normalize_pdbch_uid(k.rsplit("_", 1)[0]): v for k, v in m["index"].items()}
    assert len(uids) == len(m["index"]), "file keys -> uids is not one-to-one"
    m["index"] = uids
    json.dump(m, open(index, "w"), indent=2)
print(len(m["index"]), "ids, e.g.", next(iter(m["index"])))
