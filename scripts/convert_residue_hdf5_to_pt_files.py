#!/usr/bin/env python3
"""Convert a residue HDF5 embedding store to per-protein ``.pt`` files.

The output layout is consumed by ``ResiduePTFileStore``:

  <out>/<base-name>_pt/manifest.json
  <out>/<base-name>_pt/A0/A0A....pt

This script intentionally avoids importing the full profuse package so it can
run in an environment with h5py, numpy, torch, and tqdm.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm


def decode_id(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def safe_rel_path(protein_id: str) -> Path:
    safe = protein_id.replace("/", "_")
    prefix = safe[:2] if len(safe) >= 2 else "__"
    return Path(prefix) / f"{safe}.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-name", default="embeddings")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compression", action="store_true", help="Use zip serialization compression.")
    args = parser.parse_args()

    store_dir = args.out_dir / f"{args.base_name}_pt"
    if store_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists, refusing to overwrite: {store_dir}")
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    index: dict[str, str] = {}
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

        for i in tqdm(range(len(ids_ds)), desc="hdf5 -> pt files"):
            protein_id = decode_id(ids_ds[i])
            offset = int(offsets[i])
            length = int(lengths[i])
            arr = np.array(embeddings[offset : offset + length], copy=True)
            tensor = torch.from_numpy(arr.astype(np.float32, copy=False))

            rel_path = safe_rel_path(protein_id)
            out_path = store_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                tensor,
                out_path,
                _use_new_zipfile_serialization=bool(args.compression),
            )
            index[protein_id] = rel_path.as_posix()

    manifest = {
        "embedding_dim": embedding_dim,
        "level": level,
        "dtype": "float32",
        "source_hdf5": str(args.hdf5),
        "num_proteins": len(index),
        "index": index,
    }
    with (store_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle)

    print(f"wrote {store_dir}")
    print(f"proteins={len(index)} embedding_dim={embedding_dim}")


if __name__ == "__main__":
    main()
