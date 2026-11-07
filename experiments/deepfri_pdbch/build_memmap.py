"""Build the PDBch ESM-1b residue memmap (all 9 shards of ESM_DIR/manifest.json) into ESM_DIR/memmap (~138 GB, ~35 min).

The shards store each protein padded to the longest sequence of its embedding batch (start token removed, row i =
residue i), so the memmap is ~2.6x larger than the real residues; the padding rows are never read by StructGNN.
Run remap_memmap_index.py afterwards: the index written here is keyed by PDBch file keys, not dataset uids."""
import logging
import time

from paths import ESM_DIR
from profuse.features.residue_store import ResidueMemmapStore

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s %(message)s")
t = time.time()
s = ResidueMemmapStore.build_from_shards(manifest_path=ESM_DIR / "manifest.json", out_dir=ESM_DIR / "memmap",
                                         base_name="embeddings")
print("BUILD_SECONDS", round(time.time() - t, 1), "n_proteins", len(s), "total_residues", s.total_residues, flush=True)
