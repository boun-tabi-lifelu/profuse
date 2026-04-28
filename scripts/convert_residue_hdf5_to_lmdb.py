#!/usr/bin/env python3
"""Convert a residue HDF5 embedding store to the ProFuSE LMDB layout.

This script intentionally avoids importing the full profuse package so it can
run in a lightweight environment with only h5py, lmdb, numpy, and tqdm.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import lmdb
import numpy as np
from tqdm import tqdm


META_KEY = b"__meta__"
IDS_KEY = b"__ids__"


def decode_id(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def encode_array_f32(arr: np.ndarray) -> bytes:
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")
    length, dim = arr.shape
    header = np.array([length, dim], dtype=np.uint32).tobytes()
    return header + np.ascontiguousarray(arr).tobytes(order="C")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--map-size-gb", type=float, default=512.0)
    parser.add_argument("--write-frequency", type=int, default=2048)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sync", action="store_true", help="Use synchronous LMDB writes.")
    args = parser.parse_args()

    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists, refusing to overwrite: {args.out}")
        if args.out.is_dir():
            shutil.rmtree(args.out)
        else:
            args.out.unlink()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.hdf5, "r") as h5:
        for key in ("embeddings", "ids", "offsets", "lengths"):
            if key not in h5:
                raise ValueError(f"Invalid HDF5 store: missing {key!r}")

        embeddings = h5["embeddings"]
        ids_ds = h5["ids"]
        offsets = h5["offsets"]
        lengths = h5["lengths"]
        embedding_dim = int(embeddings.shape[1])
        level = h5.attrs.get("level", "residue")
        if isinstance(level, bytes):
            level = level.decode("utf-8")

        env = lmdb.open(
            str(args.out),
            map_size=int(args.map_size_gb * (1024**3)),
            subdir=True,
            lock=True,
            sync=bool(args.sync),
            metasync=bool(args.sync),
            readahead=False,
            meminit=False,
            max_dbs=1,
        )

        ids_written: list[str] = []
        txn = env.begin(write=True)
        txn.put(
            META_KEY,
            json.dumps(
                {
                    "embedding_dim": embedding_dim,
                    "level": level,
                    "dtype": "float32",
                    "source_hdf5": str(args.hdf5),
                }
            ).encode("utf-8"),
        )

        try:
            for i in tqdm(range(len(ids_ds)), desc="hdf5 -> lmdb"):
                protein_id = decode_id(ids_ds[i])
                offset = int(offsets[i])
                length = int(lengths[i])
                arr = np.array(embeddings[offset : offset + length], copy=True)
                txn.put(protein_id.encode("utf-8"), encode_array_f32(arr))
                ids_written.append(protein_id)

                if (i + 1) % args.write_frequency == 0:
                    txn.commit()
                    txn = env.begin(write=True)

            txn.put(IDS_KEY, json.dumps(ids_written).encode("utf-8"))
            txn.commit()
        except Exception:
            txn.abort()
            env.close()
            raise

        env.sync()
        env.close()

    print(f"wrote {args.out}")
    print(f"proteins={len(ids_written)} embedding_dim={embedding_dim}")


if __name__ == "__main__":
    main()
