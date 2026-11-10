#!/usr/bin/env python3
"""Inputs for predicting the CAFA 5 No-knowledge (NK) and Limited-knowledge (LK) targets (Zenodo 20186533).

Writes under OUT (default cafa5_nklk):
  dataset/              the inference dataset of the 4,015 NK+LK targets: test_sequences.fasta, test_annotations.tsv
                        (NK and LK ground truth, eval_terms_{no_knowledge,limited}_2025_03.tsv), and train_* copied
                        from the profuse-cafa5 inference dataset (the loader wants a training split; not used)
  queries_<ASPECT>.fasta  per aspect, the targets with ground truth in the aspect (BPO 2,239, CCO 1,882, MFO 1,179):
                        the queries of the alignment baselines, +WS and +LD
  store/residue-memmap/ ESM-1b residues of the targets in the format of the profuse-cafa5 residue memmap
                        (embeddings.npy, raw float32 rows without an .npy header, + embeddings_index.json)
  store/residuemean/    per-protein means over those residues, in the format of the residue-mean store
                        (shard_000.pt, index.json, manifest.json)
Sequences: the profuse-cafa5 sequence when the target is in profuse-cafa5 (the residue store was built from it),
otherwise the CAFA 5 FASTA. Residues: rows copied from the trimmed profuse-cafa5 residue memmap; targets missing from
it are embedded with live ESM-1b (first 1,022 residues, as the store's long proteins), after checking on 14 stored
proteins (12 random, the 2 longest) that live ESM-1b reproduces the stored rows. Residue models (ProteinCNN (ESM),
AttnPoolMLP, CrossAttnFusion) read store/residue-memmap; MeanPoolMLP and LatentFusion read store/residuemean
(experiments/scripts/paper/predict_cafa5_nklk.sh points a model at them).

Ported from outputs/cafa5_nklk/build_inputs.py (main checkout, untracked; it ran on 2026-11-04 from the
profuse-pfresgo worktree) and the inline command that wrote the per-aspect query FASTAs right after it (recorded in
the session log, not in a file). Only the hard-coded paths became arguments and the layout of OUT changed
(data/cafa5-nklk -> dataset, data/queries_<A>.fasta -> queries_<A>.fasta).

usage (profuse environment, repository root; a GPU for the live ESM-1b step):
  python experiments/scripts/paper/build_cafa5_nklk_inputs.py cafa5_nklk --zenodo cafa5_eval_zenodo/full_evaluation
  python experiments/scripts/paper/build_cafa5_nklk_inputs.py cafa5_nklk --zenodo ... --no-embeddings   # dataset + queries
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

ASPECTS = ("BPO", "CCO", "MFO")


def read_fasta(path: Path) -> dict:
    seqs, cur = {}, None
    for line in path.open():
        line = line.strip()
        if line.startswith(">"):
            cur = line[1:].split()[0]
            seqs[cur] = []
        elif cur is not None:
            seqs[cur].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def build_dataset(args) -> tuple:
    """1) targets, ground truth, sequences, query FASTAs"""
    gt = pd.concat([pd.read_csv(args.zenodo / f"eval_terms_{s}_2025_03.tsv", sep="\t")
                    for s in ("no_knowledge", "limited")])
    ids = sorted(set(gt.EntryID))
    profuse_seq = {}
    for split in ("train", "val", "test"):
        for k, v in read_fasta(args.profuse_cafa5 / f"{split}_sequences.fasta").items():
            profuse_seq.setdefault(k.split("_")[0], v)
    cafa_seq = {}
    for p in args.cafa5.rglob("*.fasta"):
        cafa_seq.update(read_fasta(p))
    seqs = {u: profuse_seq.get(u) or cafa_seq[u] for u in ids}
    data = args.out / "dataset"
    data.mkdir(parents=True, exist_ok=True)
    with (data / "test_sequences.fasta").open("w") as f:
        for u in ids:
            f.write(f">{u}\n{seqs[u]}\n")
    gt[["EntryID", "term", "aspect"]].drop_duplicates().to_csv(data / "test_annotations.tsv", sep="\t", index=False)
    for name in ("train_sequences.fasta", "train_annotations.tsv"):
        shutil.copy(args.infer_dataset / name, data / name)
    print(f"{len(ids)} proteins ({sum(u in profuse_seq for u in ids)} with a profuse-cafa5 sequence)", flush=True)

    # per-aspect queries: the targets with ground truth in the aspect, read back from the files just written
    tgt = pd.read_csv(data / "test_annotations.tsv", sep="\t")
    written = read_fasta(data / "test_sequences.fasta")
    for a in ASPECTS:
        q = sorted(set(tgt[tgt.aspect == a].EntryID))
        with open(args.out / f"queries_{a}.fasta", "w") as f:
            for u in q:
                f.write(f">{u}\n{written[u]}\n")
        print(f"queries_{a}.fasta: {len(q)} targets", flush=True)
    return ids, seqs


def build_stores(args, ids, seqs) -> None:
    import torch

    from profuse.models.encoders.sequence.esm import ESMProteinEncoder
    from profuse.models.schema.inputs import BatchProteinInput

    # 2) residue memmap for these proteins
    meta = json.load(open(args.memmap / "embeddings_index.json"))
    index = meta["index"]
    store = np.memmap(args.memmap / "embeddings.npy", dtype=meta["dtype"], mode="r",
                      shape=(meta["total_residues"], meta["embedding_dim"]))
    enc = ESMProteinEncoder(model="ESM-1b", path=args.esm_path, finetune=False, layers=None).to(args.device).eval()

    def live_residues(seq: str) -> np.ndarray:
        with torch.no_grad():
            return enc(BatchProteinInput(sequences=[seq])).embeddings[0].float().cpu().numpy()

    present = [u for u in ids if u in index]
    missing = [u for u in ids if u not in index]
    rng = np.random.default_rng(0)
    check = [present[i] for i in rng.choice(len(present), 12, replace=False)]
    check += sorted(present, key=lambda u: -len(seqs[u]))[:2]  # include ESM-1b's truncation
    worst = 0.0
    for u in check:
        o, n = index[u]["offset"], index[u]["length"]
        ref = np.asarray(store[o:o + n], dtype=np.float32)
        live = live_residues(seqs[u])
        assert live.shape == ref.shape, (u, live.shape, ref.shape, len(seqs[u]))
        worst = max(worst, float(np.abs(live - ref).max() / np.abs(ref).max()))
    print(f"live ESM-1b vs stored rows on {len(check)} proteins: max relative |diff| {worst:.2e}", flush=True)
    assert worst < 1e-2, "live ESM-1b does not reproduce the residue memmap"

    t0 = time.time()
    rows = {u: np.asarray(store[index[u]["offset"]:index[u]["offset"] + index[u]["length"]], dtype=np.float32)
            for u in present}
    for n, u in enumerate(missing):
        rows[u] = live_residues(seqs[u])
        if n % 200 == 0:
            print(f"  live {n}/{len(missing)}, {time.time() - t0:.0f}s", flush=True)
    rdir = args.out / "store/residue-memmap"
    rdir.mkdir(parents=True, exist_ok=True)
    total = sum(r.shape[0] for r in rows.values())
    # raw float32 rows without an .npy header, like the profuse-cafa5 store (read with np.memmap at offset 0)
    out = np.memmap(rdir / "embeddings.npy", mode="w+", dtype=np.float32, shape=(total, meta["embedding_dim"]))
    new_index, off = {}, 0
    for u in ids:
        r = rows[u]
        out[off:off + len(r)] = r
        new_index[u] = {"offset": off, "length": int(len(r))}
        off += len(r)
    out.flush()
    json.dump({"embedding_dim": meta["embedding_dim"], "total_residues": int(total), "dtype": "float32",
               "index": new_index}, open(rdir / "embeddings_index.json", "w"))
    print(f"residue memmap: {len(ids)} proteins, {total} residues ({len(missing)} live) -> {rdir}", flush=True)

    # 3) protein-level means (the residue-mean store format)
    mdir = args.out / "store/residuemean"
    mdir.mkdir(parents=True, exist_ok=True)
    emb = torch.stack([torch.from_numpy(rows[u][:min(len(seqs[u]), len(rows[u]))].mean(axis=0)) for u in ids])
    torch.save({"ids": ids, "embeddings": emb, "model_name": "ESM-1b", "level": "protein"}, mdir / "shard_000.pt")
    json.dump([{"id": u, "shard": "shard_000.pt", "local_idx": i} for i, u in enumerate(ids)],
              open(mdir / "index.json", "w"))
    manifest = json.load(open(args.mean_manifest))
    manifest.update(shards=["shard_000.pt"], live_esm1b_ids=missing, built=time.strftime("%F %T"),
                    note="CAFA 5 NK+LK evaluation proteins; means over the residue rows above")
    json.dump(manifest, open(mdir / "manifest.json", "w"), indent=1)
    print(f"protein means: {len(ids)} -> {mdir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, nargs="?", default=Path("cafa5_nklk"), help="output directory")
    ap.add_argument("--zenodo", type=Path, default=Path("cafa5_eval_zenodo/full_evaluation"),
                    help="full_evaluation/ of Zenodo 10.5281/zenodo.20186533 (eval_terms_*_2025_03.tsv)")
    ap.add_argument("--profuse-cafa5", type=Path, default=Path("data/benchmarks/profuse-cafa5"),
                    help="profuse-cafa5 benchmark ({train,val,test}_sequences.fasta)")
    ap.add_argument("--cafa5", type=Path, default=Path("data/benchmarks/cafa5"),
                    help="CAFA 5 data; every *.fasta below it is read (Train/train_sequences.fasta, "
                         "Test (Targets)/testsuperset.fasta)")
    ap.add_argument("--infer-dataset", type=Path, default=Path("data/infer/profuse-cafa5-test"),
                    help="profuse-cafa5 inference dataset (make_infer_dataset.py) whose train_* files are copied")
    ap.add_argument("--memmap", type=Path,
                    default=Path("data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap"),
                    help="trimmed profuse-cafa5 ESM-1b residue memmap")
    ap.add_argument("--mean-manifest", type=Path,
                    default=Path("data/embeddings/profuse-cafa5-esm1b-all-residuemean/manifest.json"),
                    help="manifest of the profuse-cafa5 residue-mean store, copied into store/residuemean")
    ap.add_argument("--esm-path", default="~/.cache/profuse/esm-1b", help="ESM-1b weights directory")
    ap.add_argument("--device", default="cuda", help="device for live ESM-1b")
    ap.add_argument("--no-embeddings", action="store_true",
                    help="write only dataset/ and the query FASTAs (enough for ProteinCNN (One-hot) and the "
                         "alignment baselines)")
    args = ap.parse_args()
    ids, seqs = build_dataset(args)
    if not args.no_embeddings:
        build_stores(args, ids, seqs)


if __name__ == "__main__":
    main()
