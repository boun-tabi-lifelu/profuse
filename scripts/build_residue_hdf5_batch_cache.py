#!/usr/bin/env python3
"""Build ready-to-use BatchProteinInput caches from a residue HDF5 store.

The cache stores one serialized BatchProteinInput per file. Training can then
use dataset.prebatched_cache_dir=<out-dir> to avoid per-step HDF5 reads and
padding.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from profuse.data.modules.datamodule import ProteinDataModule
from profuse.models.schema.inputs import BatchProteinInput
from profuse.train import _resolve_dataset_loader_config
from profuse.utils.hydra_plugins import register_experiments_searchpath


def strip_hydra_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_hydra_keys(item)
            for key, item in value.items()
            if key not in {"_target_", "_recursive_", "_convert_"}
        }
    if isinstance(value, list):
        return [strip_hydra_keys(item) for item in value]
    return value


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def decode_id(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


class ResidueHDF5Reader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.h5 = h5py.File(self.path, "r")
        self.ids = [decode_id(value) for value in self.h5["ids"][:]]
        self.id_to_i = {protein_id: i for i, protein_id in enumerate(self.ids)}
        self.offsets = self.h5["offsets"]
        self.lengths = self.h5["lengths"]
        self.embeddings = self.h5["embeddings"]
        self.embedding_dim = int(self.embeddings.shape[1])

    def close(self) -> None:
        self.h5.close()

    def has_id(self, protein_id: str) -> bool:
        return protein_id in self.id_to_i

    def get(self, protein_id: str, sequence: str | None = None) -> torch.Tensor:
        i = self.id_to_i[protein_id]
        offset = int(self.offsets[i])
        length = int(self.lengths[i])
        if sequence is not None:
            length = min(length, len(sequence))
        arr = self.embeddings[offset : offset + length]
        return torch.from_numpy(np.array(arr, copy=True))


def build_split_cache(
    *,
    reader: ResidueHDF5Reader,
    records: Sequence[Any],
    split: str,
    out_dir: Path,
    batch_size: int,
    feature_key: str,
    shuffle: bool,
    seed: int,
    drop_missing: bool,
) -> dict[str, Any]:
    records = list(records)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(records)

    missing = [record.uid for record in records if not reader.has_id(record.uid)]
    if missing and not drop_missing:
        raise KeyError(
            f"{len(missing)} {split} records are missing from HDF5. "
            f"First missing IDs: {missing[:10]}"
        )
    if missing:
        missing_set = set(missing)
        records = [record for record in records if record.uid not in missing_set]

    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    batch_paths: list[str] = []
    num_batches = (len(records) + batch_size - 1) // batch_size
    for batch_idx, batch_records in enumerate(
        tqdm(batched(records, batch_size), total=num_batches, desc=f"write {split}")
    ):
        protein_ids = [record.uid for record in batch_records]
        sequences = [record.sequence for record in batch_records]
        embeddings = [
            reader.get(record.uid, record.sequence)
            for record in batch_records
        ]
        lengths = torch.tensor([embedding.shape[0] for embedding in embeddings], dtype=torch.long)
        padded = pad_sequence(embeddings, batch_first=True)
        labels = (
            torch.tensor([record.labels for record in batch_records], dtype=torch.float32)
            if any(record.labels is not None for record in batch_records)
            else None
        )

        batch = BatchProteinInput(
            protein_ids=protein_ids,
            sequences=sequences,
            labels=labels,
            features={
                feature_key: padded,
                f"{feature_key}__lengths": lengths,
            },
        )
        rel_path = Path(split) / f"batch_{batch_idx:06d}.pt"
        torch.save(batch, out_dir / rel_path)
        batch_paths.append(str(rel_path))

    return {
        "num_records": len(records),
        "num_batches": len(batch_paths),
        "batch_size": batch_size,
        "missing_ids": missing,
        "batches": batch_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--feature-key", default="esm1b")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-existing", action="store_true")
    parser.add_argument("--no-drop-missing", action="store_true")
    parser.add_argument("--config-name", default="train")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    register_experiments_searchpath()
    conf_dir = Path(__file__).resolve().parents[1] / "profuse" / "conf"
    with initialize_config_dir(config_dir=str(conf_dir), version_base="1.1"):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)

    _resolve_dataset_loader_config(cfg)
    dataset_cfg = strip_hydra_keys(OmegaConf.to_container(cfg.dataset, resolve=True))
    dataset_cfg["prebatched_cache_dir"] = None
    batch_size = int(args.batch_size or dataset_cfg.get("batch_size") or 16)

    dm = ProteinDataModule(**dataset_cfg)
    dm.setup("fit")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists() and not args.keep_existing:
        raise SystemExit(
            f"Cache manifest already exists: {manifest_path}. "
            "Use --keep-existing to append/overwrite batch files intentionally."
        )

    reader = ResidueHDF5Reader(args.hdf5)
    try:
        manifest = {
            "source_hdf5": str(args.hdf5),
            "feature_key": args.feature_key,
            "embedding_dim": reader.embedding_dim,
            "config_name": args.config_name,
            "overrides": args.overrides,
            "splits": {},
        }
        for split, records, shuffle in (
            ("train", dm._train.records, True),
            ("val", dm._val.records, False),
            ("test", dm._test.records, False),
        ):
            manifest["splits"][split] = build_split_cache(
                reader=reader,
                records=records,
                split=split,
                out_dir=args.out_dir,
                batch_size=batch_size,
                feature_key=args.feature_key,
                shuffle=shuffle,
                seed=args.seed,
                drop_missing=not args.no_drop_missing,
            )
    finally:
        reader.close()

    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"wrote {manifest_path}")
    for split, info in manifest["splits"].items():
        print(
            f"{split}: records={info['num_records']} batches={info['num_batches']} "
            f"missing={len(info['missing_ids'])}"
        )


if __name__ == "__main__":
    main()