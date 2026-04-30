#!/usr/bin/env python3
"""Precompute SBERT/BERT GO description embeddings as a ProFuSE archive.

The output format matches ``scripts/build_anc2vec_go_embeddings.py`` so it can
be consumed by ``PrecomputedGOEmbeddingFeaturizer`` + ``PrecomputedGOEncoder``.

Examples
--------
Build embeddings for the full OBO vocabulary:

    python scripts/build_sbert_go_embeddings.py \
      --go-obo data/benchmarks/cafa5/go-basic.obo \
      --output-dir data/embeddings/profuse-cafa5-sbert-go \
      --batch-size 128

Build only the active training label space, preserving label-map order:

    python scripts/build_sbert_go_embeddings.py \
      --go-obo data/benchmarks/cafa5/go-basic.obo \
      --term2id data/embeddings/profuse-cafa5-anc2vec-go/term2id.json \
      --output-dir data/embeddings/profuse-cafa5-sbert-go \
      --batch-size 128 \
      --device cuda \
      --write-parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from profuse.models.encoders.go.sbert import load_term2desc_from_obo

LOGGER = logging.getLogger("build_sbert_go_embeddings")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute SBERT/BERT GO embeddings from GO term descriptions."
    )
    parser.add_argument(
        "--go-obo",
        required=True,
        type=Path,
        help="Path to GO ontology OBO file.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where the embedding archive will be written.",
    )
    parser.add_argument(
        "--term2id",
        type=Path,
        default=None,
        help=(
            "Optional GO term -> row index JSON. When provided, only these terms "
            "are embedded and output term2id preserves this mapping."
        ),
    )
    parser.add_argument(
        "--model-name",
        default="pritamdeka/S-BioBert-snli-multinli-stsb",
        help="SentenceTransformer or Hugging Face model name.",
    )
    parser.add_argument(
        "--model-type",
        choices=("sbert", "bert"),
        default="sbert",
        help="Use sentence-transformers encode() or vanilla HF mean pooling.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device for embedding, e.g. cuda, cuda:0, cpu. Default lets the backend choose.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Max token length for --model-type bert.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=10000,
        help="Number of GO embeddings per shard.",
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


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _load_term2id(path: Optional[Path]) -> Optional[Dict[str, int]]:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {str(term): int(idx) for term, idx in raw.items()}


def _ordered_go_ids(term2desc: Dict[str, str], term2id: Optional[Dict[str, int]]) -> List[str]:
    if term2id is None:
        return sorted(term2desc)

    duplicate_indices = len(set(term2id.values())) != len(term2id)
    if duplicate_indices:
        raise ValueError(f"term2id has duplicate indices: {len(term2id)} entries.")

    ordered = sorted(term2id, key=lambda term: term2id[term])
    missing = [term for term in ordered if term not in term2desc]
    if missing:
        preview = ", ".join(missing[:10])
        raise KeyError(
            f"{len(missing)} terms from --term2id are missing from the OBO term map. "
            f"First missing terms: {preview}"
        )
    return ordered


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
            "Output directory already contains embedding files. "
            f"Pass --overwrite to replace them:\n  - {rendered}"
        )

    if overwrite:
        for path in existing:
            path.unlink()


def _batches(values: List[str], batch_size: int) -> Iterable[List[str]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def _mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    summed = torch.sum(hidden_states * mask, dim=1)
    count = torch.clamp(mask.sum(1), min=1e-9)
    return summed / count


def _encode_sbert(
    *,
    model_name: str,
    descriptions: List[str],
    batch_size: int,
    device: Optional[str],
) -> torch.Tensor:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "--model-type sbert requires sentence-transformers to be installed."
        ) from exc

    model = SentenceTransformer(model_name)
    rows: List[torch.Tensor] = []
    for batch_idx, batch in enumerate(_batches(descriptions, batch_size), start=1):
        emb = model.encode(
            batch,
            batch_size=batch_size,
            convert_to_tensor=True,
            device=device,
            show_progress_bar=False,
        )
        rows.append(emb.detach().cpu().float())
        LOGGER.info("Encoded SBERT batch %d (%d descriptions)", batch_idx, len(batch))
    return torch.cat(rows, dim=0).contiguous()


def _encode_bert(
    *,
    model_name: str,
    descriptions: List[str],
    batch_size: int,
    device: Optional[str],
    max_length: int,
) -> torch.Tensor:
    from transformers import AutoModel, AutoTokenizer

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(torch_device)
    model.eval()

    rows: List[torch.Tensor] = []
    with torch.inference_mode():
        for batch_idx, batch in enumerate(_batches(descriptions, batch_size), start=1):
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            inputs = {key: value.to(torch_device) for key, value in inputs.items()}
            outputs = model(**inputs)
            emb = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
            rows.append(emb.detach().cpu().float())
            LOGGER.info("Encoded BERT batch %d (%d descriptions)", batch_idx, len(batch))
    return torch.cat(rows, dim=0).contiguous()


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


def _write_archive(
    *,
    output_dir: Path,
    go_obo: Path,
    go_ids: List[str],
    embeddings: torch.Tensor,
    model_name: str,
    model_type: str,
    term2id: Dict[str, int],
    shard_size: int,
    write_parquet: bool,
) -> None:
    id2term = {str(idx): go_id for go_id, idx in term2id.items()}

    torch.save(embeddings, output_dir / "go_embedding_matrix.pt")
    _write_json(output_dir / "term2id.json", term2id)
    _write_json(output_dir / "id2term.json", id2term)

    shard_paths: List[str] = []
    index_entries: List[Dict[str, Any]] = []
    for shard_idx, start in enumerate(range(0, len(go_ids), shard_size)):
        end = min(start + shard_size, len(go_ids))
        shard_go_ids = go_ids[start:end]
        shard_embeddings = embeddings[start:end].clone()
        shard_name = f"shard_{shard_idx:03d}.pt"

        torch.save(
            {
                "ids": shard_go_ids,
                "go_ids": shard_go_ids,
                "embeddings": shard_embeddings,
                "model_name": model_name,
                "level": "go",
            },
            output_dir / shard_name,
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
        "model_name": model_name,
        "source": model_type,
        "go_obo": str(go_obo),
        "embedding_dim": int(embeddings.shape[1]),
        "num_terms": len(go_ids),
        "level": "go",
        "id_column": "go_id",
        "embedding_column": "embedding",
        "matrix": "go_embedding_matrix.pt",
        "term2id": "term2id.json",
        "id2term": "id2term.json",
        "shards": shard_paths,
    }
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "index.json", index_entries)

    if write_parquet:
        parquet_path = _write_parquet(
            output_dir=output_dir,
            go_ids=go_ids,
            embeddings=embeddings,
        )
        LOGGER.info("Wrote parquet archive to %s", parquet_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if not args.go_obo.exists():
        raise FileNotFoundError(f"GO OBO file not found: {args.go_obo}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.shard_size <= 0:
        raise ValueError("--shard-size must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _check_output_dir(args.output_dir, overwrite=args.overwrite)

    term2desc = load_term2desc_from_obo(str(args.go_obo))
    requested_term2id = _load_term2id(args.term2id)
    go_ids = _ordered_go_ids(term2desc, requested_term2id)
    descriptions = [term2desc[go_id] for go_id in go_ids]

    LOGGER.info(
        "Encoding %d GO descriptions with %s (%s)",
        len(go_ids),
        args.model_name,
        args.model_type,
    )
    if args.model_type == "sbert":
        embeddings = _encode_sbert(
            model_name=args.model_name,
            descriptions=descriptions,
            batch_size=args.batch_size,
            device=args.device,
        )
    else:
        embeddings = _encode_bert(
            model_name=args.model_name,
            descriptions=descriptions,
            batch_size=args.batch_size,
            device=args.device,
            max_length=args.max_length,
        )

    if embeddings.ndim != 2 or embeddings.shape[0] != len(go_ids):
        raise ValueError(
            f"Expected embeddings with shape ({len(go_ids)}, D), got {tuple(embeddings.shape)}."
        )

    output_term2id = (
        requested_term2id
        if requested_term2id is not None
        else {go_id: idx for idx, go_id in enumerate(go_ids)}
    )
    _write_archive(
        output_dir=args.output_dir,
        go_obo=args.go_obo,
        go_ids=go_ids,
        embeddings=embeddings,
        model_name=args.model_name,
        model_type=args.model_type,
        term2id=output_term2id,
        shard_size=args.shard_size,
        write_parquet=args.write_parquet,
    )

    LOGGER.info(
        "Wrote %d GO embeddings with dim=%d to %s",
        len(go_ids),
        int(embeddings.shape[1]),
        args.output_dir,
    )


if __name__ == "__main__":
    main()
