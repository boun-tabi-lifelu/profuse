import abc
import json
import numpy as np
from profuse import logger
import torch
from pathlib import Path
from typing import Dict, Sequence, Optional, Tuple, List
from datasets import load_dataset
import logging

# Setup logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class BaseEmbeddingStore(abc.ABC):
    """
    Abstract interface for precomputed protein embeddings.

    Backends must implement get_batch(ids) → (B, d) tensor on CPU.
    """
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim

    @abc.abstractmethod
    def get_batch(self, ids: Sequence[str]) -> torch.Tensor:
        ...


class InMemoryEmbeddingStore(BaseEmbeddingStore):
    """
    Simple in-memory store: protein_id -> torch.Tensor(d,).
    Suitable for up to ~100k-200k proteins (depending on dim and RAM).
    """
    def __init__(self, id_to_emb: Dict[str, torch.Tensor]):
        # assume all tensors have same dim
        some_emb = next(iter(id_to_emb.values()))
        super().__init__(embedding_dim=some_emb.shape[-1])
        self.id_to_emb = id_to_emb

    def get_batch(self, ids: Sequence[str]) -> torch.Tensor:
        embs = []
        d = self.embedding_dim
        for pid in ids:
            e = self.id_to_emb.get(pid)
            if e is None:
                raise KeyError(f"Embedding not found for protein_id={pid}")
            if e.shape[-1] != d:
                raise ValueError(
                    f"Embedding dim mismatch for {pid}: expected {d}, got {e.shape[-1]}"
                )
            embs.append(e)
        return torch.stack(embs, dim=0)

    @classmethod
    def from_hf_dataset(
        cls,
        hf_repo_id: str,
        hf_config_name: Optional[str] = None,
        hf_split: str = "train",
        hf_cache_dir: Optional[str] = None,
        filter_ids: Optional[Sequence[str]] = None,
    ) -> "InMemoryEmbeddingStore":
        if load_dataset is None:
            raise ImportError(
                "datasets library is required to load from Hugging Face. "
                "Install with `pip install datasets`."
            )

        ds = load_dataset(
            hf_repo_id,
            name=hf_config_name,
            split=hf_split,
            cache_dir=hf_cache_dir,
        )

        wanted = set(filter_ids) if filter_ids is not None else None

        id_to_emb: Dict[str, torch.Tensor] = {}
        for ex in ds:
            pid = ex["protein_id"]
            if wanted is not None and pid not in wanted:
                continue
            e = torch.tensor(ex["embedding"], dtype=torch.float32)
            id_to_emb[pid] = e

        return cls(id_to_emb)

class MemmapEmbeddingStore(BaseEmbeddingStore):
    """
    Memory-mapped store backed by a NumPy .npy file plus an id->index mapping.

    - embeddings.npy: shape (N, d), dtype float32, memory-mapped
    - index.json: {protein_id: row_index}
    """
    def __init__(
        self,
        data_path: Path,
        index_path: Path,
    ):
        if not data_path.exists() or not index_path.exists():
            raise FileNotFoundError(f"MemmapEmbeddingStore: missing {data_path} or {index_path}")

        self.data_path = data_path
        self.index_path = index_path

        with index_path.open("r", encoding="utf-8") as f:
            self.id_to_idx: Dict[str, int] = json.load(f)

        # open memmap in read-only mode
        mm = np.load(data_path, mmap_mode="r")  # shape (N, d)
        if mm.ndim != 2:
            raise ValueError(f"Expected 2D memmap, got shape {mm.shape}")
        self.mm = mm
        super().__init__(embedding_dim=int(mm.shape[1]))

    def get_batch(self, ids: Sequence[str]) -> torch.Tensor:
        indices = []
        for pid in ids:
            idx = self.id_to_idx.get(pid)
            if idx is None:
                raise KeyError(f"Embedding not found for protein_id={pid}")
            indices.append(idx)

        # NumPy advanced indexing returns a new array, but underlying reads are paged.
        arr = self.mm[indices]  # (B, d), float32
        return torch.from_numpy(arr)

    # ---------- build from HF dataset ----------

    @classmethod
    def build_from_hf_dataset(
        cls,
        hf_repo_id: str,
        hf_config_name: Optional[str],
        hf_split: str,
        out_dir: Path,
        base_name: str = "embeddings",
        hf_cache_dir: Optional[str] = None,
        filter_ids: Optional[Sequence[str]] = None,
        overwrite: bool = False,
    ) -> "MemmapEmbeddingStore":
        """
        Build memmap + index from HF dataset, optionally filtering to a subset
        of protein_ids. This is a one-time cost; subsequent runs just call load().
        """
        from huggingface_hub import hf_hub_download

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        data_path = out_dir / f"protein_embeddings.parquet"

        if data_path.exists() and not overwrite:
            raise FileExistsError(
                f"{data_path} already exists. "
                "Pass overwrite=True to rebuild."
            )

        ds = load_dataset(
            hf_repo_id,
            name=hf_config_name,
            split=hf_split,
            cache_dir=hf_cache_dir,
        )

        ids: List[str] = []
        embs: List[torch.Tensor] = []
        wanted = set(filter_ids) if filter_ids is not None else None

        # --- New path: Parquet / data-only dataset ---
        if "protein_id" in ds.features and "embedding" in ds.features:
            for ex in ds:
                pid = ex["protein_id"]
                if wanted is not None and pid not in wanted:
                    continue

                # embedding is typically a 1D list[float]
                emb_np = np.asarray(ex["embedding"], dtype="float32")

                # If someone used Array2D(shape=(1, dim)) you might see (1, dim)
                if emb_np.ndim == 2 and emb_np.shape[0] == 1:
                    emb_np = emb_np[0]

                if emb_np.ndim != 1:
                    raise ValueError(
                        f"Expected 1D embedding for protein_id={pid}, got shape {emb_np.shape}"
                    )

                ids.append(pid)
                embs.append(torch.from_numpy(emb_np))

        #  manifest + shards (for old datasets) ---
        elif len(ds) == 1 and "shards" in ds.features:
            manifest = ds[0]
            shard_names = manifest["shards"]

            for shard_rel in shard_names:
                local_shard_path = hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=shard_rel,  # e.g. "embeddings/ESM-2-8M_shard_000.pt"
                    repo_type="dataset",
                    cache_dir=hf_cache_dir,
                )

                shard = torch.load(local_shard_path, map_location="cpu")
                shard_ids = shard["protein_ids"]
                shard_embs = shard["embeddings"]

                if isinstance(shard_embs, torch.Tensor):
                    # (N, d)
                    for pid, e in zip(shard_ids, shard_embs):
                        if wanted is not None and pid not in wanted:
                            continue
                        ids.append(pid)
                        embs.append(e.detach().clone())
                else:
                    # list of 1D tensors / arrays
                    for pid, e in zip(shard_ids, shard_embs):
                        if wanted is not None and pid not in wanted:
                            continue
                        e = torch.as_tensor(e, dtype=torch.float32)
                        ids.append(pid)
                        embs.append(e)

        else:
            raise ValueError(
                "Unsupported HF dataset format for building memmap.\n"
                f"Features: {ds.features}, len={len(ds)}\n"
                "Expected either:\n"
                "  - per-row 'protein_id' + 'embedding' (Parquet/data-only dataset), or\n"
                "  - single-row manifest with 'shards'."
            )

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        store = build_memmap_from_tensors(
            ids=ids,
            embs=embs,
            out_dir=out_dir,
            base_name=base_name,
            overwrite=overwrite,
        )
        return store

    @classmethod
    def load_existing(
        cls,
        out_dir: Path,
        base_name: str = "embeddings",
    ) -> "MemmapEmbeddingStore":
        out_dir = Path(out_dir)
        data_path = out_dir / f"{base_name}.npy"
        index_path = out_dir / f"{base_name}_index.json"
        if not data_path.exists() or not index_path.exists():
            raise FileNotFoundError(f"MemmapEmbeddingStore: missing {data_path} or {index_path}")        
        return cls(data_path=data_path, index_path=index_path)


def build_memmap_from_tensors(
    ids: Sequence[str],
    embs: Sequence[torch.Tensor],
    out_dir: Path | str,
    base_name: str = "embeddings",
    overwrite: bool = False,
) -> "MemmapEmbeddingStore":
    """
    Build a memory-mapped embedding matrix + index from in-memory tensors.

    This is the "local training" path when you already have all embeddings
    in Python (e.g. coming from embed_protein.py), and you want to create
    a MemmapEmbeddingStore without going through Hugging Face again.

    Files written:
      - <out_dir>/<base_name>.npy          (float32, shape [N, d])
      - <out_dir>/<base_name>_index.json   ({protein_id: row_index})

    Returns:
      MemmapEmbeddingStore pointing at the newly created files.
    """
    from .precomputed_store import MemmapEmbeddingStore  # local import to avoid cycles

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = out_dir / f"{base_name}.npy"
    index_path = out_dir / f"{base_name}_index.json"

    if (data_path.exists() or index_path.exists()) and not overwrite:
        raise FileExistsError(
            f"{data_path} or {index_path} already exists. "
            "Pass overwrite=True to rebuild."
        )

    if len(ids) != len(embs):
        raise ValueError(
            f"build_memmap_from_tensors: ids ({len(ids)}) and embs ({len(embs)}) "
            f"must have the same length."
        )

    if not embs:
        raise ValueError("build_memmap_from_tensors: got empty embeddings list.")

    # Determine embedding dimension from first non-empty tensor
    first = None
    for e in embs:
        if isinstance(e, torch.Tensor) and e.numel() > 0:
            first = e
            break
    if first is None:
        raise ValueError("build_memmap_from_tensors: all embeddings are empty.")

    if first.dim() != 1:
        raise ValueError(
            f"build_memmap_from_tensors: expected 1D embeddings, got dim={first.dim()} "
            f"for the first non-empty tensor with shape={tuple(first.shape)}"
        )

    N = len(embs)
    d = first.shape[0]

    # Create memmap and fill
    mm = np.memmap(data_path, mode="w+", dtype=np.float32, shape=(N, d))

    for i, e in enumerate(embs):
        if not isinstance(e, torch.Tensor):
            e = torch.as_tensor(e, dtype=torch.float32)
        if e.dim() != 1:
            raise ValueError(
                f"Embedding at index {i} is not 1D, got shape={tuple(e.shape)}"
            )
        if e.shape[0] != d:
            raise ValueError(
                f"Embedding dim mismatch at index {i}: expected {d}, got {e.shape[0]}"
            )

        mm[i] = e.detach().cpu().numpy().astype(np.float32)

    mm.flush()

    # Build id -> index mapping
    id_to_idx = {pid: i for i, pid in enumerate(ids)}
    with index_path.open("w", encoding="utf-8") as f:
        json.dump(id_to_idx, f)

    # Return a ready-to-use store
    return MemmapEmbeddingStore(data_path=data_path, index_path=index_path)


if __name__ == "__main__":
    # Example usage
    store = MemmapEmbeddingStore.build_from_hf_dataset(
        hf_repo_id="gokceuludogan/profuse-embeddings-cafa5-esm2-8m-all",
        hf_config_name=None,
        hf_split="train",
        out_dir=Path("./embedding_store"),
        filter_ids=["P12345", "Q67890"],
        overwrite=True,
    )

    batch_embs = store.get_batch(["P12345", "Q67890"])
    print(batch_embs.shape)  # should be (2, d)