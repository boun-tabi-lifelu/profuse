#!/usr/bin/env python3
"""Trim padded residue memmap embeddings into a compact HDF5 store.

This avoids re-running the PLM. It reads an existing residue memmap plus its
offset/length index, slices each protein to the true FASTA sequence length, and
writes the HDF5 layout consumed by ResidueHDF5Store.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


def read_fasta_lengths(path: Path) -> dict[str, int]:
    lengths: dict[str, int] = {}
    current_id: str | None = None
    current_len = 0

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    lengths[current_id] = current_len
                current_id = line[1:].split()[0]
                current_len = 0
            else:
                current_len += len(line)

    if current_id is not None:
        lengths[current_id] = current_len

    return lengths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-memmap", required=True, type=Path)
    parser.add_argument("--src-index", required=True, type=Path)
    parser.add_argument("--fasta", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compression", default="lzf")
    parser.add_argument("--chunk-rows", type=int, default=8192)
    parser.add_argument("--batch-proteins", type=int, default=128)
    args = parser.parse_args()

    with args.src_index.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    dim = int(meta["embedding_dim"])
    total_rows = int(meta["total_residues"])
    index = {
        pid: (int(v["offset"]), int(v["length"]))
        for pid, v in meta["index"].items()
    }

    lengths: dict[str, int] = {}
    for fasta in args.fasta:
        lengths.update(read_fasta_lengths(fasta))

    missing = [pid for pid in index if pid not in lengths]
    if missing:
        raise SystemExit(
            f"Missing FASTA lengths for {len(missing)} proteins; first={missing[:5]}"
        )

    trimmed_total = sum(min(lengths[pid], stored_len) for pid, (_, stored_len) in index.items())
    src = np.memmap(args.src_memmap, mode="r", dtype=np.float32, shape=(total_rows, dim))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise SystemExit(f"Output exists, refusing to overwrite: {args.out}")

    ids = list(index.keys())
    string_dtype = h5py.string_dtype(encoding="utf-8")
    compression = None if args.compression.lower() in {"none", "null", "false", "0"} else args.compression

    with h5py.File(args.out, "w") as h5:
        h5.attrs["level"] = "residue"
        h5.attrs["embedding_dim"] = dim
        h5.attrs["total_residues"] = trimmed_total

        emb_ds = h5.create_dataset(
            "embeddings",
            shape=(trimmed_total, dim),
            dtype="float32",
            chunks=(min(args.chunk_rows, max(trimmed_total, 1)), dim),
            compression=compression,
        )
        id_ds = h5.create_dataset("ids", shape=(len(ids),), dtype=string_dtype)
        off_ds = h5.create_dataset("offsets", shape=(len(ids),), dtype=np.int64)
        len_ds = h5.create_dataset("lengths", shape=(len(ids),), dtype=np.int32)

        cursor = 0
        for start in tqdm(range(0, len(ids), args.batch_proteins), desc="trim"):
            batch_ids = ids[start : start + args.batch_proteins]
            batch_lengths = [
                min(lengths[pid], index[pid][1])
                for pid in batch_ids
            ]
            batch_total = sum(batch_lengths)
            buf = np.empty((batch_total, dim), dtype=np.float32)

            batch_cursor = 0
            for local_i, (pid, true_len) in enumerate(zip(batch_ids, batch_lengths)):
                src_offset, _ = index[pid]
                buf[batch_cursor : batch_cursor + true_len] = src[
                    src_offset : src_offset + true_len
                ]
                global_i = start + local_i
                id_ds[global_i] = pid
                off_ds[global_i] = cursor + batch_cursor
                len_ds[global_i] = true_len
                batch_cursor += true_len

            emb_ds[cursor : cursor + batch_total] = buf
            cursor += batch_total

        if cursor != trimmed_total:
            raise RuntimeError(f"cursor={cursor}, expected={trimmed_total}")

    print(f"wrote {args.out}")
    print(f"proteins={len(ids)} dim={dim} trimmed_total_residues={trimmed_total}")
    print(f"size_gib_estimate={trimmed_total * dim * 4 / 1024**3:.1f}")


if __name__ == "__main__":
    main()
