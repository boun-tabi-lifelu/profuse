#!/usr/bin/env python3
"""Append missing protein embeddings to a local profuse embedding archive."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
from tqdm import tqdm
import torch

from profuse.data.dataset import ProteinDataset
from profuse.models.encoders.sequence.esm import ESMProteinEncoder
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput, BatchResidueEmbeddingOutput


LOGGER = logging.getLogger("update_missing_protein_embeddings")
SHARD_RE = re.compile(r"^shard_(\d+)\.pt$")


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    tmp_path.replace(path)


def _load_sequences_from_split_dir(dataset_dir: Path) -> Dict[str, str]:
    sequences: Dict[str, str] = {}
    for split in ("train", "val", "test"):
        fasta_path = dataset_dir / f"{split}_sequences.fasta"
        if fasta_path.exists():
            sequences.update(ProteinDataset.load_sequences(fasta_path))
    return sequences


def _load_dataset_sequences(dataset_path: Path) -> Dict[str, str]:
    """Load uid -> sequence from a saved ProteinDataset or split-style directory."""
    try:
        dataset = ProteinDataset.load_from_path(dataset_path)
    except Exception as exc:
        split_sequences = _load_sequences_from_split_dir(dataset_path)
        if split_sequences:
            return split_sequences
        raise RuntimeError(f"Could not load dataset sequences from {dataset_path}") from exc

    sequences: Dict[str, str] = {}
    for uid, record in dataset.records.items():
        if record.sequence:
            sequences[str(uid)] = str(record.sequence)
    return sequences


def _load_id_file(path: Path) -> List[str]:
    ids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line.split()[0])
    return ids


def _ids_from_index_payload(payload: Any) -> set[str]:
    if isinstance(payload, Mapping):
        return {str(key) for key in payload}
    if isinstance(payload, list):
        ids = set()
        for entry in payload:
            if isinstance(entry, Mapping) and "id" in entry:
                ids.add(str(entry["id"]))
        return ids
    return set()


def _manifest_shards(manifest: Mapping[str, Any]) -> List[str]:
    return [str(name) for name in manifest.get("shards", []) or []]


def _disk_shards(archive_dir: Path) -> List[str]:
    return sorted(
        (path.name for path in archive_dir.glob("shard_*.pt")),
        key=lambda name: int(SHARD_RE.match(name).group(1)) if SHARD_RE.match(name) else name,
    )


def _all_archive_shards(archive_dir: Path, manifest: Mapping[str, Any]) -> List[str]:
    seen: set[str] = set()
    shards: List[str] = []
    for shard_name in [*_manifest_shards(manifest), *_disk_shards(archive_dir)]:
        shard_name = str(Path(shard_name).name)
        if shard_name in seen:
            continue
        seen.add(shard_name)
        shards.append(shard_name)
    return shards


def _ids_from_shards(archive_dir: Path, shard_names: Sequence[str]) -> set[str]:
    ids: set[str] = set()
    for shard_rel in shard_names:
        shard_path = archive_dir / str(shard_rel)
        if not shard_path.exists():
            LOGGER.warning("Embedding shard is missing on disk: %s", shard_path)
            continue
        shard = torch.load(shard_path, map_location="cpu")
        shard_ids = shard.get("ids") or shard.get("protein_ids")
        if shard_ids is None:
            LOGGER.warning("Shard has no ids/protein_ids field: %s", shard_path)
            continue
        ids.update(str(pid) for pid in shard_ids)
    return ids


def _load_existing_ids(archive_dir: Path, manifest: Mapping[str, Any]) -> set[str]:
    index_ids = _ids_from_index_payload(_read_json(archive_dir / "index.json", []))
    shard_ids = _ids_from_shards(archive_dir, _all_archive_shards(archive_dir, manifest))
    if index_ids and shard_ids and index_ids != shard_ids:
        LOGGER.warning(
            "index.json and archive shards disagree: index_ids=%d shard_ids=%d union=%d",
            len(index_ids),
            len(shard_ids),
            len(index_ids | shard_ids),
        )
    return index_ids | shard_ids


def _next_shard_index(archive_dir: Path, manifest: Mapping[str, Any]) -> int:
    max_idx = -1
    for name in _all_archive_shards(archive_dir, manifest):
        match = SHARD_RE.match(Path(name).name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def _batched(items: Sequence[Tuple[str, str]], batch_size: int) -> Iterable[List[Tuple[str, str]]]:
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def _pool_protein_embeddings(output: Any) -> torch.Tensor:
    if isinstance(output, BatchProteinEmbeddingOutput):
        embeddings = output.embeddings
        if not isinstance(embeddings, torch.Tensor):
            return torch.stack([torch.as_tensor(e, dtype=torch.float32) for e in embeddings], dim=0)
        return embeddings

    if not isinstance(output, BatchResidueEmbeddingOutput):
        raise TypeError(f"Expected ESM batch output, got {type(output)}")

    embeddings = output.embeddings
    if isinstance(embeddings, torch.Tensor):
        if embeddings.ndim != 3:
            raise ValueError(f"Expected residue embeddings [B, L, D], got {tuple(embeddings.shape)}")
        return embeddings.mean(dim=1)

    pooled = []
    for emb in embeddings:
        emb = torch.as_tensor(emb, dtype=torch.float32)
        if emb.ndim != 2:
            raise ValueError(f"Expected residue embedding [L, D], got {tuple(emb.shape)}")
        pooled.append(emb.mean(dim=0))
    return torch.stack(pooled, dim=0)


def _encode_missing(
    *,
    items: Sequence[Tuple[str, str]],
    model_name: str,
    model_path: str,
    device: str,
    batch_size: int,
) -> List[Tuple[str, torch.Tensor]]:
    encoder = ESMProteinEncoder(model=model_name, path=model_path, finetune=False)
    encoder.eval()
    encoder.to(device)

    encoded: List[Tuple[str, torch.Tensor]] = []
    with torch.no_grad():
        for batch_items in tqdm(_batched(items, batch_size)):
            batch_ids = [pid for pid, _ in batch_items]
            batch_sequences = [seq for _, seq in batch_items]
            batch = BatchProteinInput(protein_ids=batch_ids, sequences=batch_sequences)
            output = encoder(batch)
            pooled = _pool_protein_embeddings(output).detach().cpu().to(dtype=torch.float32)
            if pooled.ndim != 2 or pooled.shape[0] != len(batch_ids):
                raise ValueError(
                    f"Bad pooled embedding shape {tuple(pooled.shape)} for {len(batch_ids)} ids"
                )
            encoded.extend((pid, emb.clone()) for pid, emb in zip(batch_ids, pooled))
            # LOGGER.info("Encoded %d/%d missing proteins", len(encoded), len(items))
    return encoded


def _append_shards(
    *,
    archive_dir: Path,
    encoded: Sequence[Tuple[str, torch.Tensor]],
    manifest: Dict[str, Any],
    start_shard_idx: int,
    shard_size: int,
    model_name: str,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    new_shards: List[str] = []
    new_index_entries: List[Dict[str, Any]] = []
    shard_idx = start_shard_idx

    for chunk in _batched(list(encoded), shard_size):
        ids = [pid for pid, _ in chunk]
        embeddings = torch.stack([emb for _, emb in chunk], dim=0)
        shard_name = f"shard_{shard_idx:03d}.pt"
        shard_path = archive_dir / shard_name
        if shard_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing shard: {shard_path}")

        torch.save(
            {
                "ids": ids,
                "embeddings": embeddings,
                "model_name": model_name,
                "level": "protein",
            },
            shard_path,
        )
        new_shards.append(shard_name)
        for local_idx, pid in enumerate(ids):
            new_index_entries.append({"id": pid, "shard": shard_name, "local_idx": local_idx})
        LOGGER.info("Wrote %s with %d embeddings", shard_path, len(ids))
        shard_idx += 1

    if encoded:
        embedding_dim = int(encoded[0][1].numel())
        manifest.setdefault("model_name", model_name)
        manifest["embedding_dim"] = int(manifest.get("embedding_dim") or embedding_dim)
        manifest["level"] = "protein"
        manifest.setdefault("shards", [])
        manifest["shards"].extend(new_shards)

    return new_shards, new_index_entries


def _index_entries_from_shards(archive_dir: Path, shard_names: Sequence[str]) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_count = 0
    for shard_name in shard_names:
        shard_path = archive_dir / str(shard_name)
        shard = torch.load(shard_path, map_location="cpu")
        shard_ids = shard.get("ids") or shard.get("protein_ids")
        if shard_ids is None:
            raise ValueError(f"Shard has no ids/protein_ids field: {shard_path}")
        for local_idx, pid in enumerate(shard_ids):
            pid = str(pid)
            if pid in by_id:
                duplicate_count += 1
            by_id[pid] = {"id": pid, "shard": str(shard_name), "local_idx": int(local_idx)}
    if duplicate_count:
        LOGGER.warning("Found %d duplicate embedding rows across shards; keeping the last occurrence.", duplicate_count)
    return list(by_id.values())


def _export_deduplicated_parquet(
    *,
    archive_dir: Path,
    index_entries: Sequence[Mapping[str, Any]],
    parquet_filename: str = "embeddings.parquet",
) -> Path:
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError("Writing embeddings.parquet requires the `datasets` package.") from exc

    entries_by_shard: Dict[str, List[Mapping[str, Any]]] = {}
    for entry in index_entries:
        entries_by_shard.setdefault(str(entry["shard"]), []).append(entry)

    all_ids: List[str] = []
    all_embs: List[List[float]] = []
    for shard_name in sorted(entries_by_shard, key=lambda name: int(SHARD_RE.match(Path(name).name).group(1)) if SHARD_RE.match(Path(name).name) else name):
        shard_path = archive_dir / shard_name
        shard = torch.load(shard_path, map_location="cpu")
        embs = shard.get("embeddings")
        if embs is None:
            raise ValueError(f"Shard has no embeddings field: {shard_path}")
        for entry in sorted(entries_by_shard[shard_name], key=lambda item: int(item["local_idx"])):
            local_idx = int(entry["local_idx"])
            emb = embs[local_idx] if isinstance(embs, torch.Tensor) else embs[local_idx]
            emb = torch.as_tensor(emb, dtype=torch.float32)
            if emb.ndim != 1:
                raise ValueError(
                    f"Expected 1D protein embedding for {entry['id']} in {shard_path}, got {tuple(emb.shape)}"
                )
            all_ids.append(str(entry["id"]))
            all_embs.append(emb.numpy().tolist())

    parquet_path = archive_dir / parquet_filename
    Dataset.from_dict({"protein_id": all_ids, "embedding": all_embs}).to_parquet(str(parquet_path))
    LOGGER.info("Wrote deduplicated parquet rows=%d path=%s", len(all_ids), parquet_path)
    return parquet_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Append ESM protein-level embeddings for dataset proteins missing from "
            "a local profuse embedding archive."
        )
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Dataset file/directory to scan.")
    parser.add_argument("--archive-dir", required=True, type=Path, help="Embedding archive directory to update.")
    parser.add_argument("--ids-file", type=Path, help="Optional newline-delimited IDs to restrict the update.")
    parser.add_argument("--model", default="ESM-1b", help="ESM model name to use.")
    parser.add_argument("--model-path", default="~/.cache/profuse/esm-1b", help="ESM weight cache path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8, help="Encoding batch size.")
    parser.add_argument("--shard-size", type=int, default=4096, help="New shard size.")
    parser.add_argument("--no-parquet", action="store_true", help="Do not rebuild embeddings.parquet.")
    parser.add_argument("--dry-run", action="store_true", help="Report missing IDs without writing files.")
    parser.add_argument("--missing-output", type=Path, help="Optional path to write missing IDs.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")

    dataset_path = args.dataset.expanduser().resolve()
    archive_dir = args.archive_dir.expanduser().resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)

    sequences = _load_dataset_sequences(dataset_path)
    if args.ids_file:
        wanted_ids = _load_id_file(args.ids_file.expanduser().resolve())
        sequences = {pid: sequences[pid] for pid in wanted_ids if pid in sequences}
        missing_sequences = sorted(set(wanted_ids) - set(sequences))
        if missing_sequences:
            raise KeyError(f"{len(missing_sequences)} requested IDs have no sequence, first={missing_sequences[:5]}")

    manifest_path = archive_dir / "manifest.json"
    manifest: Dict[str, Any] = _read_json(manifest_path, {})
    existing_ids = _load_existing_ids(archive_dir, manifest)
    manifest_shards = set(_manifest_shards(manifest))
    archive_shards = _all_archive_shards(archive_dir, manifest)
    orphan_shards = [name for name in archive_shards if name not in manifest_shards]

    missing_items = sorted((pid, seq) for pid, seq in sequences.items() if pid not in existing_ids)
    LOGGER.info(
        "Dataset sequences=%d existing_embeddings=%d missing=%d orphan_shards=%d",
        len(sequences),
        len(existing_ids),
        len(missing_items),
        len(orphan_shards),
    )
    if orphan_shards:
        LOGGER.warning(
            "Found shard files not listed in manifest.json; they will be added on write: %s",
            orphan_shards[:10],
        )

    if args.missing_output:
        args.missing_output.parent.mkdir(parents=True, exist_ok=True)
        args.missing_output.write_text(
            "".join(f"{pid}\n" for pid, _ in missing_items),
            encoding="utf-8",
        )

    if not missing_items and not orphan_shards:
        LOGGER.info("No missing embeddings or manifest repairs found.")
        return

    if args.dry_run:
        LOGGER.info("Dry run requested; not writing embeddings.")
        return

    if orphan_shards:
        manifest["shards"] = archive_shards

    encoded: List[Tuple[str, torch.Tensor]] = []
    if missing_items:
        encoded = _encode_missing(
            items=missing_items,
            model_name=args.model,
            model_path=args.model_path,
            device=args.device,
            batch_size=args.batch_size,
        )

    new_shards: List[str] = []
    if encoded:
        start_shard_idx = _next_shard_index(archive_dir, manifest)
        new_shards, _ = _append_shards(
            archive_dir=archive_dir,
            encoded=encoded,
            manifest=manifest,
            start_shard_idx=start_shard_idx,
            shard_size=args.shard_size,
            model_name=args.model,
        )

    index_path = archive_dir / "index.json"
    index_entries = _index_entries_from_shards(
        archive_dir,
        [str(path) for path in manifest.get("shards", [])],
    )
    _write_json_atomic(index_path, index_entries)
    _write_json_atomic(manifest_path, manifest)
    LOGGER.info("Updated %s and %s", manifest_path, index_path)

    if not args.no_parquet:
        _export_deduplicated_parquet(
            archive_dir=archive_dir,
            index_entries=index_entries,
            parquet_filename="embeddings.parquet",
        )
        LOGGER.info("Rebuilt embeddings.parquet")

    LOGGER.info("Added %d embeddings across %d new shards", len(encoded), len(new_shards))


if __name__ == "__main__":
    main()
