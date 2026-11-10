"""Clean protein-level ESM-1b store for CAFA3: per-protein means of ESM-1b residue embeddings, no padding.

data/embeddings/cafa3-esm1b-all (used by the ESM1b-MLP split/filter/drift experiments) was mean-pooled over padded
batches (store_check.md: 88% of sampled proteins differ from the per-sequence mean by more than 1%). There is no CAFA3
residue store, so this embeds every protein of that store with live ESM-1b (encoder of main >= 1c023ca, #237).
To rule out padding entirely, batches only contain sequences of the same token length (min(len, 1022)); BOS/EOS are
dropped by the encoder. Same ids, order and format as the original (manifest.json, 4096-row .pt shards, index.json),
the format of profuse-cafa5-esm1b-all-residuemean. A sample is re-embedded one sequence per batch as a check.

usage (profuse env, GPU, from the repository root; code at or after 1c023ca):
    python experiments/scripts/paper/build_cafa3_residuemean_store.py data/embeddings/cafa3-esm1b-all-residuemean
Defaults are the paths of the paper's build; see --help. Copied from outputs/store_check/build_cafa3_residuemean_store.py
(run with the fd86240 checkout); only the hard-coded paths became arguments.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser(description="Per-protein means of live ESM-1b residue embeddings for the CAFA3 store.")
ap.add_argument("out_dir", type=Path, help="new store directory (must not exist)")
ap.add_argument("--orig-store", type=Path, default=Path("data/embeddings/cafa3-esm1b-all"),
                help="protein-level store whose ids, id order and manifest the new store keeps")
ap.add_argument("--benchmarks-dir", type=Path, default=Path("data/benchmarks"),
                help="reads sequences from <dir>/cafa3/**/*.fasta, then <dir>/profuse-cafa3*/**/*.fasta")
ap.add_argument("--esm-path", default="~/.cache/profuse/esm-1b", help="ESM-1b weights directory")
args = ap.parse_args()
ORIG, BENCH = args.orig_store, args.benchmarks_dir / "cafa3"
SHARD, MAXLEN, MAXTOK = 4096, 1022, 24000
out = args.out_dir
out.mkdir(parents=True, exist_ok=False)

def read_fasta(path):
    out, uid = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            uid = line[1:].split()[0]
            out[uid] = []
        elif uid:
            out[uid].append(line)
    return {k: "".join(v) for k, v in out.items()}


# sequences from every CAFA3-derived benchmark (data/benchmarks/cafa3 first); conflicting sequences are reported
seqs, conflicts = {}, 0
files = sorted(BENCH.rglob("*.fasta")) + sorted(f for d in sorted(args.benchmarks_dir.glob("profuse-cafa3*"))
                                                for f in d.rglob("*.fasta"))
for f in files:
    for k, v in read_fasta(f).items():
        if k in seqs and seqs[k] != v:
            conflicts += 1
        seqs.setdefault(k, v)
print(f"{len(files)} FASTA files, {conflicts} conflicting duplicate records", flush=True)
ids = [e["id"] for e in json.load(open(ORIG / "index.json"))]
missing = [p for p in ids if p not in seqs]
assert not missing, f"{len(missing)} store ids without a CAFA3 sequence, e.g. {missing[:5]}"
print(f"{len(ids)} proteins; {len(seqs)} CAFA3 sequences", flush=True)

from profuse.models.encoders.sequence.esm import ESMProteinEncoder  # noqa: E402
from profuse.models.schema.inputs import BatchProteinInput  # noqa: E402

enc = ESMProteinEncoder(model="ESM-1b", path=args.esm_path, finetune=False, layers=None).cuda().eval()


def embed(batch):
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        e = enc(BatchProteinInput(sequences=[seqs[p] for p in batch])).embeddings.float()
    return e  # (B, L, 1280); all sequences in a batch have the same token length, so no padding


groups = defaultdict(list)
for p in ids:
    groups[min(len(seqs[p]), MAXLEN)].append(p)
emb, t0, done = {}, time.time(), 0
for L in sorted(groups):
    members = groups[L]
    bs = max(1, MAXTOK // max(L, 1))
    for i in range(0, len(members), bs):
        b = members[i:i + bs]
        e = embed(b)
        assert e.shape[1] == L, (L, tuple(e.shape))
        for p, v in zip(b, e.mean(dim=1).cpu()):
            emb[p] = v
        done += len(b)
    if done // 20000 != (done - len(members)) // 20000:
        print(f"  {done}/{len(ids)} embedded, {time.time() - t0:.0f}s", flush=True)

# check: one sequence per batch reproduces the length-grouped batches
rng = np.random.default_rng(0)
check = [ids[i] for i in rng.choice(len(ids), 20, replace=False)] + sorted(ids, key=lambda p: -len(seqs[p]))[:2]
worst = max(float((embed([p])[0].mean(0).cpu() - emb[p]).norm() / emb[p].norm()) for p in check)
print(f"single-sequence vs batched means on {len(check)} proteins: max relative diff {worst:.2e}", flush=True)
assert worst < 1e-3

manifest = json.load(open(ORIG / "manifest.json"))
shards, rows = [], []
for s in range(0, len(ids), SHARD):
    chunk = ids[s:s + SHARD]
    name = f"shard_{s // SHARD:03d}.pt"
    torch.save({"ids": chunk, "embeddings": torch.stack([emb[p] for p in chunk]),
                "model_name": manifest.get("model_name", "ESM-1b"), "level": "protein"}, out / name)
    shards.append(name)
    rows += [{"id": p, "shard": name, "local_idx": i} for i, p in enumerate(chunk)]
manifest.update(shards=shards, pooling="per-protein mean of live ESM-1b residue embeddings (no BOS/EOS/padding; "
                "batches of equal token length; first 1,022 residues)", built=time.strftime("%F %T"))
manifest.pop("parquet", None)
json.dump(rows, open(out / "index.json", "w"))
json.dump(manifest, open(out / "manifest.json", "w"), indent=1)

orig = {}
for name in json.load(open(ORIG / "manifest.json"))["shards"]:
    sh = torch.load(ORIG / name, map_location="cpu")
    orig.update(zip(sh["ids"], sh["embeddings"]))
rel = np.array([float((orig[p].float() - emb[p]).norm() / emb[p].norm()) for p in ids])
print(f"original vs clean: median relative diff {np.median(rel):.3f}; < 1e-3 for {(rel < 1e-3).mean():.1%}; "
      f"wrote {len(shards)} shards to {out}", flush=True)
