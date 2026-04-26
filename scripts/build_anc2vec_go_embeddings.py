#!/usr/bin/env python3
"""Train anc2vec GO embeddings and export them as a ProFuSE archive.

The main outputs are:

  - ``go_embedding_matrix.pt``: Tensor[num_terms, embedding_dim]
  - ``term2id.json`` / ``id2term.json``: vocabulary for OneHotGOFeaturizer
  - ``manifest.json`` + ``shard_*.pt``: loadable with InMemoryEmbeddingStore
  - ``embeddings.parquet``: optional row format with ``go_id`` and ``embedding``

Examples
--------
Train and save:

    python scripts/build_anc2vec_go_embeddings.py \
      --go-obo data/benchmarks/cafa3/go.obo \
      --output-dir data/embeddings/cafa3-anc2vec-go \
      --embedding-sz 200 \
      --batch-sz 64 \
      --num-epochs 100 \
      --write-parquet

Load as a GO featurizer + pretrained encoder:

    import json
    import torch
    from profuse.features.go_featurizer import OneHotGOFeaturizer
    from profuse.models.encoders.go.pretrained import PretrainedGOEncoder

    out_dir = "data/embeddings/cafa3-anc2vec-go"
    with open(f"{out_dir}/term2id.json") as f:
        term2id = json.load(f)
    embeddings = torch.load(f"{out_dir}/go_embedding_matrix.pt", map_location="cpu")

    go_featurizer = OneHotGOFeaturizer(term2id=term2id)
    go_encoder = PretrainedGOEncoder(embeddings=embeddings, freeze=True)

Load through the generic dense embedding store:

    from profuse.features.precomputed_store import InMemoryEmbeddingStore

    store = InMemoryEmbeddingStore.from_dataset(
        local_dir="data/embeddings/cafa3-anc2vec-go",
        id_column="go_id",
        embedding_column="embedding",
    )
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch

LOGGER = logging.getLogger("build_anc2vec_go_embeddings")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train anc2vec embeddings from a GO OBO file and export them."
    )
    parser.add_argument(
        "--go-obo",
        required=True,
        type=Path,
        help="Path to the GO ontology OBO file, for example data/benchmarks/cafa3/go.obo.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where the embedding archive will be written.",
    )
    parser.add_argument("--embedding-sz", type=int, default=200)
    parser.add_argument("--batch-sz", type=int, default=64)
    parser.add_argument("--num-epochs", type=int, default=100)
    parser.add_argument(
        "--shard-size",
        type=int,
        default=10000,
        help="Number of GO embeddings per shard.",
    )
    parser.add_argument(
        "--model-name",
        default="anc2vec",
        help="Model name stored in manifest and shards.",
    )
    parser.add_argument(
        "--write-parquet",
        action="store_true",
        help="Also write embeddings.parquet using the datasets package.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing files in an existing output directory.",
    )
    return parser.parse_args()


def _as_1d_float_tensor(value: Any, *, go_id: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 1:
        raise ValueError(
            f"Expected a 1D embedding for {go_id}, got shape {tuple(tensor.shape)}."
        )
    return tensor.contiguous()


def _sorted_go_ids(ids: Iterable[str]) -> List[str]:
    return sorted(str(go_id) for go_id in ids)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _write_parquet(
    *,
    output_dir: Path,
    go_ids: List[str],
    embeddings: torch.Tensor,
) -> Path:
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError(
            "--write-parquet requires the `datasets` package to be installed."
        ) from exc

    dataset = Dataset.from_dict(
        {
            "go_id": go_ids,
            "embedding": embeddings.numpy().astype("float32").tolist(),
        }
    )
    parquet_path = output_dir / "embeddings.parquet"
    dataset.to_parquet(str(parquet_path))
    return parquet_path


def _check_output_dir(output_dir: Path, *, overwrite: bool) -> None:
    blocking_files = [
        "go_embedding_matrix.pt",
        "term2id.json",
        "id2term.json",
        "manifest.json",
        "index.json",
        "embeddings.parquet",
    ]
    existing = [output_dir / name for name in blocking_files if (output_dir / name).exists()]
    existing.extend(sorted(output_dir.glob("shard_*.pt")))

    if existing and not overwrite:
        rendered = "\n  - ".join(str(path) for path in existing[:10])
        if len(existing) > 10:
            rendered += f"\n  - ... {len(existing) - 10} more"
        raise FileExistsError(
            f"Output directory already contains embedding files. "
            f"Pass --overwrite to replace them:\n  - {rendered}"
        )

    if overwrite:
        for path in existing:
            path.unlink()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if not args.go_obo.exists():
        raise FileNotFoundError(f"GO OBO file not found: {args.go_obo}")
    if args.embedding_sz <= 0:
        raise ValueError("--embedding-sz must be positive.")
    if args.batch_sz <= 0:
        raise ValueError("--batch-sz must be positive.")
    if args.num_epochs <= 0:
        raise ValueError("--num-epochs must be positive.")
    if args.shard_size <= 0:
        raise ValueError("--shard-size must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _check_output_dir(args.output_dir, overwrite=args.overwrite)

    try:
        import anc2vec.train as builder
    except ImportError as exc:
        raise RuntimeError(
            "Could not import anc2vec. Install anc2vec in this environment before "
            "running the script."
        ) from exc

    LOGGER.info(
        "Training anc2vec from %s with embedding_sz=%d batch_sz=%d num_epochs=%d",
        args.go_obo,
        args.embedding_sz,
        args.batch_sz,
        args.num_epochs,
    )
    embedding_dict = builder.fit(
        str(args.go_obo),
        embedding_sz=args.embedding_sz,
        batch_sz=args.batch_sz,
        num_epochs=args.num_epochs,
    )
    if not embedding_dict:
        raise ValueError("anc2vec returned an empty embedding dictionary.")

    go_ids = _sorted_go_ids(embedding_dict.keys())
    rows = [_as_1d_float_tensor(embedding_dict[go_id], go_id=go_id) for go_id in go_ids]
    embedding_dim = int(rows[0].numel())
    if embedding_dim != args.embedding_sz:
        LOGGER.warning(
            "Requested embedding_sz=%d, but exported vectors have dimension %d.",
            args.embedding_sz,
            embedding_dim,
        )
    for go_id, row in zip(go_ids, rows):
        if int(row.numel()) != embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch for {go_id}: "
                f"expected {embedding_dim}, got {row.numel()}."
            )

    embeddings = torch.stack(rows, dim=0).contiguous()
    term2id = {go_id: idx for idx, go_id in enumerate(go_ids)}
    id2term = {str(idx): go_id for go_id, idx in term2id.items()}

    torch.save(embeddings, args.output_dir / "go_embedding_matrix.pt")
    _write_json(args.output_dir / "term2id.json", term2id)
    _write_json(args.output_dir / "id2term.json", id2term)

    shard_paths: List[str] = []
    index_entries: List[Dict[str, Any]] = []
    for shard_idx, start in enumerate(range(0, len(go_ids), args.shard_size)):
        end = min(start + args.shard_size, len(go_ids))
        shard_go_ids = go_ids[start:end]
        shard_embeddings = embeddings[start:end].clone()
        shard_name = f"shard_{shard_idx:03d}.pt"

        torch.save(
            {
                "ids": shard_go_ids,
                "go_ids": shard_go_ids,
                "embeddings": shard_embeddings,
                "model_name": args.model_name,
                "level": "go",
            },
            args.output_dir / shard_name,
        )
        shard_paths.append(shard_name)

        for local_idx, go_id in enumerate(shard_go_ids):
            index_entries.append(
                {
                    "id": go_id,
                    "go_id": go_id,
                    "shard": shard_name,
                    "local_idx": int(local_idx),
                    "row_idx": int(start + local_idx),
                }
            )

    manifest = {
        "model_name": args.model_name,
        "source": "anc2vec",
        "go_obo": str(args.go_obo),
        "embedding_dim": embedding_dim,
        "num_terms": len(go_ids),
        "level": "go",
        "id_column": "go_id",
        "embedding_column": "embedding",
        "matrix": "go_embedding_matrix.pt",
        "term2id": "term2id.json",
        "id2term": "id2term.json",
        "shards": shard_paths,
        "anc2vec": {
            "embedding_sz": args.embedding_sz,
            "batch_sz": args.batch_sz,
            "num_epochs": args.num_epochs,
        },
    }
    _write_json(args.output_dir / "manifest.json", manifest)
    _write_json(args.output_dir / "index.json", index_entries)

    parquet_path: Optional[Path] = None
    if args.write_parquet:
        parquet_path = _write_parquet(
            output_dir=args.output_dir,
            go_ids=go_ids,
            embeddings=embeddings,
        )
        LOGGER.info("Wrote parquet archive to %s", parquet_path)

    LOGGER.info(
        "Wrote %d GO embeddings with dim=%d to %s",
        len(go_ids),
        embedding_dim,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
