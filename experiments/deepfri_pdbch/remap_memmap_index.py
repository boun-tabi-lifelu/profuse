"""Re-key the PDBch ESM-1b memmap index from PDBch file keys (154L-A_1) to dataset record uids (154l_A).

Without this, every ResidueMemmapStore lookup misses, get_batch returns empty tensors (only a warning: "ids missing
from index"), and StructGNN (ESM) trains on all-zero node features. Offsets and lengths are unchanged; the original
index is kept as embeddings_index.filekey.json. The remap is one-to-one on PDBch (36,633 ids)."""
import json
import shutil

from paths import ESM_DIR
from profuse.data.io.pdbch import normalize_pdbch_uid

d = ESM_DIR / "memmap"
src, backup = d / "embeddings_index.json", d / "embeddings_index.filekey.json"
if not backup.exists():
    shutil.copy2(src, backup)
m = json.load(open(backup))
new = {normalize_pdbch_uid(k.rsplit("_", 1)[0]): v for k, v in m["index"].items()}
if len(new) != len(m["index"]):
    raise SystemExit(f"remap is not one-to-one: {len(m['index'])} file keys -> {len(new)} uids")
m["index"] = new
m["note"] = ("keys remapped from PDBch file keys (e.g. 154L-A_1) to dataset record uids (154l_A) via normalize_pdbch_uid; "
             "offsets/lengths unchanged; original in embeddings_index.filekey.json")
json.dump(m, open(src, "w"), indent=2)
print(len(new), "ids;", list(new.items())[:1])
