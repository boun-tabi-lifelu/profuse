"""Build a clean protein-level ESM-1b store: per-protein means over the trimmed residue memmap.

data/embeddings/profuse-cafa5-esm1b-all (used by the LatentFusion GO ablation) was mean-pooled over
padded batches, so most vectors include EOS/pad positions (see the reduce-pooling-padding notes).
This store holds, for the same 142,938 proteins, the mean of each protein's residue rows in
data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap (the residues PFresGO and
SPROF-GO read), trimmed to the sequence length as ProteinFeaturizer does. Proteins missing from the
memmap are embedded with live ESM-1b one sequence per batch (no padding; [:, 1:-1] drops BOS/EOS).
Same format as the original (manifest.json + 4096-row .pt shards + index.json); no parquet.

usage (profuse env, GPU for the live ESM-1b fallback, from the repository root):
    python experiments/scripts/paper/build_cafa5_residuemean_store.py data/embeddings/profuse-cafa5-esm1b-all-residuemean
Defaults are the paths of the paper's build; see --help. Copied from
experiments/s13_new_methods/latentfusion/build_residuemean_store.py (branch experiments/s13-new-methods), which
built the store on 2026-10-21 from the profuse-pfresgo worktree; only the hard-coded paths became arguments.
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ap = argparse.ArgumentParser(description="Per-protein means over the trimmed ESM-1b residue memmap.")
ap.add_argument("out_dir", type=Path, help="new store directory (must not exist)")
ap.add_argument("--orig-store", type=Path, default=Path("data/embeddings/profuse-cafa5-esm1b-all"),
                help="protein-level store whose ids, id order and manifest the new store keeps")
ap.add_argument("--memmap", type=Path, default=Path("data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap"),
                help="trimmed residue memmap (embeddings.npy + embeddings_index.json)")
ap.add_argument("--dataset-h5", type=Path, default=Path("data/benchmarks/profuse-cafa5-l-min10/dataset.h5"),
                help="dataset whose records give the sequences")
ap.add_argument("--esm-path", default="~/.cache/profuse/esm-1b", help="ESM-1b weights directory")
args = ap.parse_args()
ORIG, MEMMAP, DATASET = args.orig_store, args.memmap, args.dataset_h5
SHARD = 4096
out = args.out_dir
out.mkdir(parents=True, exist_ok=False)

ids = [e["id"] for e in json.load(open(ORIG / "index.json"))]
meta = json.load(open(MEMMAP / "embeddings_index.json"))
index = meta["index"]
store = np.memmap(MEMMAP / "embeddings.npy", dtype=meta["dtype"], mode="r",
                  shape=(meta["total_residues"], meta["embedding_dim"]))
with h5py.File(DATASET, "r") as f:
    seqs = {}
    for raw in f["records_json"][:]:
        r = json.loads(raw)
        seqs[r["uid"]] = r["sequence"]
missing = [p for p in ids if p not in index]
assert all(p in seqs for p in ids), "store ids without a sequence"
print(f"{len(ids)} proteins, {len(missing)} not in the residue memmap", flush=True)

# 1) means over the memmap, read in offset order
t0 = time.time()
emb = {}
for n, pid in enumerate(sorted((p for p in ids if p in index), key=lambda p: index[p]["offset"])):
    o, length = index[pid]["offset"], index[pid]["length"]
    k = min(len(seqs[pid]), length)
    emb[pid] = torch.from_numpy(np.asarray(store[o:o + k], dtype=np.float32).mean(axis=0))
    if n % 20000 == 0:
        print(f"  {n} memmap means, {time.time() - t0:.0f}s", flush=True)

# 2) live ESM-1b for the proteins missing from the memmap, checked against memmap rows first
from profuse.models.encoders.sequence.esm import ESMProteinEncoder  # noqa: E402
from profuse.models.schema.inputs import BatchProteinInput  # noqa: E402

enc = ESMProteinEncoder(model="ESM-1b", path=args.esm_path, finetune=False, layers=None).cuda().eval()


def live_residues(seq):
    with torch.no_grad():
        return enc(BatchProteinInput(sequences=[seq])).embeddings[0].float().cpu()


rng = np.random.default_rng(0)
present = [p for p in ids if p in index]
check = [present[i] for i in rng.choice(len(present), 12, replace=False)]
check += sorted(present, key=lambda p: -len(seqs[p]))[:2]  # include ESM-1b's truncation
worst = 0.0
for pid in check:
    live = live_residues(seqs[pid])
    o, length = index[pid]["offset"], index[pid]["length"]
    k = min(len(seqs[pid]), length)
    ref = torch.from_numpy(np.asarray(store[o:o + k], dtype=np.float32))
    assert live.shape == ref.shape, (pid, tuple(live.shape), tuple(ref.shape), len(seqs[pid]))
    worst = max(worst, float((live - ref).abs().max() / ref.abs().max()))
print(f"live ESM-1b vs memmap on {len(check)} proteins (lengths {min(len(seqs[p]) for p in check)}–"
      f"{max(len(seqs[p]) for p in check)}): max relative |diff| {worst:.2e}", flush=True)
assert worst < 1e-2, "live ESM-1b does not reproduce the residue memmap"
for pid in missing:
    emb[pid] = live_residues(seqs[pid]).mean(dim=0)
print(f"live ESM-1b means for {len(missing)} proteins", flush=True)

# 3) write shards in the original store's id order, plus index and manifest
manifest = json.load(open(ORIG / "manifest.json"))
shards, index_rows = [], []
for s in range(0, len(ids), SHARD):
    chunk = ids[s:s + SHARD]
    name = f"shard_{s // SHARD:03d}.pt"
    torch.save({"ids": chunk, "embeddings": torch.stack([emb[p] for p in chunk]),
                "model_name": manifest.get("model_name", "ESM-1b"), "level": "protein"}, out / name)
    shards.append(name)
    index_rows += [{"id": p, "shard": name, "local_idx": i} for i, p in enumerate(chunk)]
manifest.update(shards=shards, pooling="mean over the trimmed residue memmap (no BOS/EOS/padding)",
                source_residue_store=str(MEMMAP),
                live_esm1b_ids=missing, built=time.strftime("%F %T"))
json.dump(index_rows, open(out / "index.json", "w"))
json.dump(manifest, open(out / "manifest.json", "w"), indent=1)

# 4) how far the original (padded-batch) vectors were from the clean means
orig = {}
for name in json.load(open(ORIG / "manifest.json"))["shards"]:
    sh = torch.load(ORIG / name, map_location="cpu")
    orig.update(zip(sh["ids"], sh["embeddings"]))
rel = np.array([float((orig[p] - emb[p]).norm() / emb[p].norm()) for p in ids])
print(f"original vs clean: median relative error {np.median(rel):.3f}, exact (<1e-4) for "
      f"{(rel < 1e-4).mean():.1%} of proteins; wrote {len(shards)} shards to {out}", flush=True)
