#!/usr/bin/env python3
"""Convert a residue HDF5 store to the ResidueMemmapStore layout.

Input HDF5 layout is the one consumed by ResidueHDF5Store:

  /embeddings  float32 [total_residues, D]
  /ids         str     [N]
  /offsets     int64   [N]
  /lengths     int32   [N]

Output memmap layout is:

  {base}.npy
  {base}_index.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


def decode_id(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, type=Path, help="Input HDF5 file.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--out-base", default="embeddings")
    parser.add_argument("--chunk-rows", type=int, default=262144)
    parser.add_argument(
        "--rdcc-nbytes-mib",
        type=int,
        default=1024,
        help="HDF5 raw data chunk cache size in MiB.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_memmap_path = args.out_dir / f"{args.out_base}.npy"
    out_index_path = args.out_dir / f"{args.out_base}_index.json"

    if not args.src.exists():
        raise SystemExit(f"Input HDF5 not found: {args.src}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = [path for path in (out_memmap_path, out_index_path) if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "Output exists, refusing to overwrite without --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    with h5py.File(
        args.src,
        "r",
        rdcc_nbytes=args.rdcc_nbytes_mib * 1024 * 1024,
    ) as h5:
        for key in ("embeddings", "ids", "offsets", "lengths"):
            if key not in h5:
                raise SystemExit(f"Missing required HDF5 dataset: {key}")

        emb = h5["embeddings"]
        if emb.ndim != 2:
            raise SystemExit(f"Expected embeddings to be 2D, got shape={emb.shape}")

        total_rows = int(emb.shape[0])
        dim = int(emb.shape[1])
        dtype = np.dtype(emb.dtype)
        num_ids = int(h5["ids"].shape[0])

        print(
            f"src={args.src} proteins={num_ids} rows={total_rows} dim={dim} dtype={dtype}"
        )
        print(
            f"out={out_memmap_path} size_gib_estimate="
            f"{total_rows * dim * dtype.itemsize / 1024**3:.1f}"
        )

        dst = np.memmap(
            out_memmap_path,
            mode="w+",
            dtype=dtype,
            shape=(total_rows, dim),
        )

        for start in tqdm(range(0, total_rows, args.chunk_rows), desc="copy embeddings"):
            end = min(start + args.chunk_rows, total_rows)
            emb.read_direct(
                dst,
                source_sel=np.s_[start:end, :],
                dest_sel=np.s_[start:end, :],
            )

        dst.flush()
        del dst

        ids = [decode_id(value) for value in h5["ids"][:]]
        offsets = h5["offsets"][:]
        lengths = h5["lengths"][:]

    if not (len(ids) == len(offsets) == len(lengths)):
        raise RuntimeError(
            f"HDF5 index arrays differ in length: ids={len(ids)} "
            f"offsets={len(offsets)} lengths={len(lengths)}"
        )

    meta = {
        "embedding_dim": dim,
        "total_residues": total_rows,
        "dtype": str(dtype),
        "index": {
            pid: {"offset": int(offset), "length": int(length)}
            for pid, offset, length in zip(ids, offsets, lengths)
        },
    }
    with out_index_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print(f"wrote {out_memmap_path}")
    print(f"wrote {out_index_path}")


if __name__ == "__main__":
    main()
