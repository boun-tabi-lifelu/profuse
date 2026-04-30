#!/usr/bin/env python3
"""Trim padded residue memmap embeddings into a compact memmap store.

Reads an existing ResidueMemmapStore layout:

  embeddings.npy
  embeddings_index.json

and writes a compact store with the same layout, slicing each protein to its
true sequence length from one or more FASTA files. This avoids re-running the
PLM and keeps the output compatible with backend=memmap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", required=True, type=Path)
    parser.add_argument("--src-base", default="embeddings")
    parser.add_argument("--fasta", action="append", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--out-base", default="embeddings")
    parser.add_argument("--batch-proteins", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--missing",
        choices=("error", "skip", "stored"),
        default="error",
        help=(
            "How to handle ids missing from FASTA lengths: error, skip them, "
            "or keep their stored memmap length."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_memmap_path = args.src_dir / f"{args.src_base}.npy"
    src_index_path = args.src_dir / f"{args.src_base}_index.json"
    out_memmap_path = args.out_dir / f"{args.out_base}.npy"
    out_index_path = args.out_dir / f"{args.out_base}_index.json"

    if not src_memmap_path.exists():
        raise SystemExit(f"Source memmap not found: {src_memmap_path}")
    if not src_index_path.exists():
        raise SystemExit(f"Source index not found: {src_index_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = [path for path in (out_memmap_path, out_index_path) if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "Output exists, refusing to overwrite without --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    with src_index_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    dim = int(meta["embedding_dim"])
    total_rows = int(meta["total_residues"])
    dtype = np.dtype(meta.get("dtype", "float32"))
    src_index = {
        pid: (int(value["offset"]), int(value["length"]))
        for pid, value in meta["index"].items()
    }

    fasta_lengths: dict[str, int] = {}
    for fasta in args.fasta:
        fasta_lengths.update(read_fasta_lengths(fasta))

    missing = [pid for pid in src_index if pid not in fasta_lengths]
    if missing and args.missing == "error":
        raise SystemExit(
            f"Missing FASTA lengths for {len(missing)} proteins; first={missing[:5]}. "
            "Use --missing skip or --missing stored to continue."
        )

    ids: list[str] = []
    lengths: dict[str, int] = {}
    for pid, (_, stored_len) in src_index.items():
        true_len = fasta_lengths.get(pid)
        if true_len is None:
            if args.missing == "skip":
                continue
            true_len = stored_len
        trim_len = min(int(true_len), stored_len)
        ids.append(pid)
        lengths[pid] = trim_len

    trimmed_total = sum(lengths[pid] for pid in ids)
    print(
        f"source_proteins={len(src_index)} output_proteins={len(ids)} "
        f"missing_lengths={len(missing)} dim={dim}"
    )
    print(
        f"source_rows={total_rows} trimmed_rows={trimmed_total} "
        f"size_gib_estimate={trimmed_total * dim * dtype.itemsize / 1024**3:.1f}"
    )

    src = np.memmap(src_memmap_path, mode="r", dtype=dtype, shape=(total_rows, dim))
    dst = np.memmap(out_memmap_path, mode="w+", dtype=dtype, shape=(trimmed_total, dim))

    out_index: dict[str, tuple[int, int]] = {}
    cursor = 0
    for start in tqdm(range(0, len(ids), args.batch_proteins), desc="trim"):
        batch_ids = ids[start : start + args.batch_proteins]
        batch_total = sum(lengths[pid] for pid in batch_ids)
        buf = np.empty((batch_total, dim), dtype=dtype)

        batch_cursor = 0
        for pid in batch_ids:
            src_offset, _ = src_index[pid]
            trim_len = lengths[pid]
            buf[batch_cursor : batch_cursor + trim_len] = src[
                src_offset : src_offset + trim_len
            ]
            out_index[pid] = (cursor + batch_cursor, trim_len)
            batch_cursor += trim_len

        dst[cursor : cursor + batch_total] = buf
        cursor += batch_total

    if cursor != trimmed_total:
        raise RuntimeError(f"cursor={cursor}, expected={trimmed_total}")

    dst.flush()
    del src
    del dst

    out_meta = {
        "embedding_dim": dim,
        "total_residues": trimmed_total,
        "dtype": str(dtype),
        "index": {
            pid: {"offset": offset, "length": length}
            for pid, (offset, length) in out_index.items()
        },
    }
    with out_index_path.open("w", encoding="utf-8") as handle:
        json.dump(out_meta, handle, indent=2)

    print(f"wrote {out_memmap_path}")
    print(f"wrote {out_index_path}")


if __name__ == "__main__":
    main()
