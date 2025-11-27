# profuse/features/precomputed_store.py
from __future__ import annotations

import abc
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from datasets import load_dataset
from numpy.lib.format import open_memmap

# Optional: if you have profuse.logger, you can still keep that;
# here we standardize on stdlib logging.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class BaseEmbeddingStore(abc.ABC):
    """
    Abstract interface for precomputed embeddings keyed by string IDs.

    This is intentionally generic: IDs may represent proteins, GO terms,
    nodes, etc.

    Implementations may represent:
      - dense, fixed-size embeddings:
          get_batch(ids) -> Tensor[B, D]
      - ragged / sequence embeddings (e.g., residue-level, token-level):
          get_batch(ids) -> List[Tensor[L_i, D]]

    The caller is responsible for knowing what shape to expect based on
    the concrete store (e.g. protein-level vs residue-level).
    """

    def __init__(self, embedding_dim: int):
        self.embedding_dim = int(embedding_dim)

    @abc.abstractmethod
    def get_batch(self, ids: Sequence[str]) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Return embeddings for the given IDs.

        For dense stores, this MUST be a contiguous Tensor[B, D].
        For ragged / sequence stores, this MUST be a list of Tensors[L_i, D].
        """
        ...

    # ------------------------------------------------------------------ #
    # Generic loader for *dense* (1D) embeddings from HF/local archives
    # ------------------------------------------------------------------ #
    @staticmethod
    def collect_dense_embeddings(
        *,
        # HF source (optional)
        hf_repo_id: Optional[str] = None,
        hf_config_name: Optional[str] = None,
        hf_split: Optional[str] = "train",
        hf_cache_dir: Optional[str] = None,
        # Local source (optional)
        local_dir: Optional[Path] = None,
        # Schema
        id_column: str = "protein_id",
        embedding_column: str = "embedding",
        # Filter
        filter_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[str], List[torch.Tensor]]:
        """
        Collect dense (1D) embeddings from either:
          - a Hugging Face dataset  (hf_repo_id != None), or
          - a local directory       (local_dir != None)

        This is *generic*: the ID need not be a protein. You control
        the ID column name via `id_column`.

        Supported formats (dense 1D embeddings only):

        HF mode (hf_repo_id is not None):
        ---------------------------------
        1) Row dataset with columns:
             `<id_column>` (str), `<embedding_column>` (1D list/array)
        2) Manifest dataset:
             a single row with field 'shards' (list of .pt paths in the repo)
             each shard .pt has:
                {
                  "<id_column>s": List[str]    # e.g. "protein_ids", "go_ids"
                  "embeddings": Tensor[N, D] or List[Tensor[D]]
                }

        Local mode (local_dir is not None):
        -----------------------------------
        1) local_dir / "protein_embeddings.parquet"  (name kept for backwards compat)
             - loaded via `load_dataset("parquet", data_files=...)["train"]`
             - same columns: `<id_column>`, `<embedding_column>`
        2) local_dir / "manifest.json"
             - manifest["shards"] listing shard .pt files
             - each shard same format as HF shards

        Returns:
            ids  : List[str]
            embs : List[Tensor[D]]

        Raises:
            ValueError / FileNotFoundError on schema or path issues.
        """
        if hf_repo_id is None and local_dir is None:
            raise ValueError("Either hf_repo_id or local_dir must be provided.")

        wanted = set(filter_ids) if filter_ids is not None else None
        ids: List[str] = []
        embs: List[torch.Tensor] = []

        # ------------------------------------------------------------------ #
        # A. HF mode
        # ------------------------------------------------------------------ #
        if hf_repo_id is not None:
            from huggingface_hub import hf_hub_download

            if hf_split is None:
                hf_split = "train"

            ds = load_dataset(
                hf_repo_id,
                name=hf_config_name,
                split=hf_split,
                cache_dir=hf_cache_dir,
            )

            # Case A1: row dataset with `<id_column>` + `<embedding_column>`
            if id_column in ds.features and embedding_column in ds.features:
                logger.info(
                    "HF dense embeddings: row dataset with columns '%s' and '%s'.",
                    id_column,
                    embedding_column,
                )
                for ex in ds:
                    eid = ex[id_column]
                    if wanted is not None and eid not in wanted:
                        continue

                    emb_np = np.asarray(ex[embedding_column], dtype="float32")
                    # handle (1, D) -> (D,)
                    if emb_np.ndim == 2 and emb_np.shape[0] == 1:
                        emb_np = emb_np[0]
                    if emb_np.ndim != 1:
                        raise ValueError(
                            f"Expected 1D embedding for id={eid}, got shape {emb_np.shape}"
                        )

                    ids.append(str(eid))
                    embs.append(torch.from_numpy(emb_np))

            # Case A2: manifest dataset with 'shards'
            elif len(ds) == 1 and "shards" in ds.features:
                logger.info("HF dense embeddings: manifest dataset with shards.")
                manifest = ds[0]
                shard_names = manifest["shards"]

                for shard_rel in shard_names:
                    local_shard_path = hf_hub_download(
                        repo_id=hf_repo_id,
                        filename=shard_rel,
                        repo_type="dataset",
                        cache_dir=hf_cache_dir,
                    )

                    shard = torch.load(local_shard_path, map_location="cpu")
                    # Try to detect the ID list key:
                    # usually f"{id_column}s" (protein_ids, go_ids), or fallback to "ids".
                    shard_ids_key_candidates = [f"{id_column}s", "ids"]
                    shard_ids_key = None
                    for cand in shard_ids_key_candidates:
                        if cand in shard:
                            shard_ids_key = cand
                            break
                    if shard_ids_key is None:
                        raise ValueError(
                            f"Shard {shard_rel} is missing an ID list key; "
                            f"tried {shard_ids_key_candidates}."
                        )

                    shard_ids = shard[shard_ids_key]
                    shard_embs = shard["embeddings"]

                    if isinstance(shard_embs, torch.Tensor):
                        # Tensor[N, D]
                        if shard_embs.ndim != 2:
                            raise ValueError(
                                f"Shard {shard_rel} has tensor embeddings with shape "
                                f"{tuple(shard_embs.shape)}; expected 2D [N, D]."
                            )
                        for eid, e in zip(shard_ids, shard_embs):
                            eid = str(eid)
                            if wanted is not None and eid not in wanted:
                                continue
                            ids.append(eid)
                            embs.append(e.detach().clone())
                    else:
                        # list-of-embeddings (each 1D)
                        for eid, e in zip(shard_ids, shard_embs):
                            eid = str(eid)
                            if wanted is not None and eid not in wanted:
                                continue
                            e = torch.as_tensor(e, dtype=torch.float32)
                            if e.ndim != 1:
                                raise ValueError(
                                    f"Shard {shard_rel} embedding for id={eid} "
                                    f"must be 1D, got shape {tuple(e.shape)}"
                                )
                            ids.append(eid)
                            embs.append(e)

            else:
                raise ValueError(
                    "Unsupported HF dataset format for dense embeddings.\n"
                    f"Features: {ds.features}, len={len(ds)}\n"
                    "Expected either:\n"
                    f"  - per-row '{id_column}' + '{embedding_column}', or\n"
                    "  - single-row manifest with 'shards'."
                )

            return ids, embs

        # ------------------------------------------------------------------ #
        # B. Local mode
        # ------------------------------------------------------------------ #
        assert local_dir is not None
        local_dir = Path(local_dir)
        parquet_path = local_dir / "embeddings.parquet"  # name kept for compat
        manifest_path = local_dir / "manifest.json"

        # Case B1: local parquet
        if parquet_path.exists():
            logger.info("Local dense embeddings: parquet at %s", parquet_path)
            ds = load_dataset(
                "parquet",
                data_files=str(parquet_path),
            )["train"]

            if id_column not in ds.features or embedding_column not in ds.features:
                raise ValueError(
                    f"Local parquet at {parquet_path} must have '{id_column}' "
                    f"and '{embedding_column}' columns."
                )

            for ex in ds:
                eid = ex[id_column]
                if wanted is not None and eid not in wanted:
                    continue

                emb_np = np.asarray(ex[embedding_column], dtype="float32")
                if emb_np.ndim == 2 and emb_np.shape[0] == 1:
                    emb_np = emb_np[0]
                if emb_np.ndim != 1:
                    raise ValueError(
                        f"Expected 1D embedding for id={eid}, got shape {emb_np.shape}"
                    )

                ids.append(str(eid))
                embs.append(torch.from_numpy(emb_np))
            return ids, embs

        # Case B2: local manifest + shards
        if manifest_path.exists():
            logger.info("Local dense embeddings: manifest + shards in %s", local_dir)
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)

            shard_names = manifest.get("shards", [])
            if not shard_names:
                raise ValueError(
                    f"Manifest at {manifest_path} has no 'shards' field or it's empty."
                )

            for shard_rel in shard_names:
                shard_path = (local_dir / shard_rel).resolve()
                if not shard_path.exists():
                    raise FileNotFoundError(f"Shard file not found: {shard_path}")

                shard = torch.load(shard_path, map_location="cpu")

                shard_ids_key_candidates = [f"{id_column}s", "ids"]
                shard_ids_key = None
                for cand in shard_ids_key_candidates:
                    if cand in shard:
                        shard_ids_key = cand
                        break
                if shard_ids_key is None:
                    raise ValueError(
                        f"Local shard {shard_path} is missing ID list key; "
                        f"tried {shard_ids_key_candidates}."
                    )

                shard_ids = shard[shard_ids_key]
                shard_embs = shard["embeddings"]

                if isinstance(shard_embs, torch.Tensor):
                    # Tensor[N, D]
                    if shard_embs.ndim != 2:
                        raise ValueError(
                            f"Local shard {shard_path} has tensor embeddings with shape "
                            f"{tuple(shard_embs.shape)}; expected 2D [N, D]."
                        )
                    for eid, e in zip(shard_ids, shard_embs):
                        eid = str(eid)
                        if wanted is not None and eid not in wanted:
                            continue
                        ids.append(eid)
                        embs.append(e.detach().clone())
                else:
                    # list-of-embeddings (each 1D)
                    for eid, e in zip(shard_ids, shard_embs):
                        eid = str(eid)
                        if wanted is not None and eid not in wanted:
                            continue
                        e = torch.as_tensor(e, dtype=torch.float32)
                        if e.ndim != 1:
                            raise ValueError(
                                f"Local shard {shard_path} embedding for id={eid} "
                                f"must be 1D, got shape {tuple(e.shape)}"
                            )
                        ids.append(eid)
                        embs.append(e)

            return ids, embs

        raise FileNotFoundError(
            f"No supported local dataset found in {local_dir}.\n"
            "Expected either:\n"
            f"  - {parquet_path} (parquet with '{id_column}' + '{embedding_column}'), or\n"
            f"  - {manifest_path} (JSON with 'shards' list)."
        )


class InMemoryEmbeddingStore(BaseEmbeddingStore):
    """
    Simple in-memory store: id -> Tensor[D].
    """

    def __init__(self, id_to_emb: Dict[str, torch.Tensor]) -> None:
        if not id_to_emb:
            raise ValueError("InMemoryEmbeddingStore: id_to_emb is empty")

        some_emb = next(iter(id_to_emb.values()))
        if some_emb.dim() != 1:
            raise ValueError(
                f"InMemoryEmbeddingStore expects 1D embeddings, "
                f"got shape={tuple(some_emb.shape)}"
            )

        super().__init__(embedding_dim=some_emb.shape[0])
        self.id_to_emb = id_to_emb

    def get_batch(self, ids: Sequence[str]) -> torch.Tensor:
        d = self.embedding_dim
        embs: List[torch.Tensor] = []
        for eid in ids:
            e = self.id_to_emb.get(eid)
            if e is None:
                raise KeyError(f"Embedding not found for id={eid}")
            if e.shape[-1] != d:
                raise ValueError(
                    f"Embedding dim mismatch for {eid}: expected {d}, got {e.shape[-1]}"
                )
            embs.append(e)

        if not embs:
            return torch.empty(0, d, dtype=torch.float32)

        return torch.stack(embs, dim=0)

    # ------------------------------------------------------------------ #
    # From HF/local dataset (dense) – via collect_dense_embeddings
    # ------------------------------------------------------------------ #
    @classmethod
    def from_dataset(
        cls,
        *,
        hf_repo_id: Optional[str] = None,
        hf_config_name: Optional[str] = None,
        hf_split: Optional[str] = "train",
        hf_cache_dir: Optional[str] = None,
        local_dir: Optional[Union[str, Path]] = None,
        id_column: str = "protein_id",
        embedding_column: str = "embedding",
        filter_ids: Optional[Sequence[str]] = None,
    ) -> "InMemoryEmbeddingStore":
        local_dir_path = Path(local_dir) if local_dir is not None else None

        ids, embs = BaseEmbeddingStore.collect_dense_embeddings(
            hf_repo_id=hf_repo_id,
            hf_config_name=hf_config_name,
            hf_split=hf_split,
            hf_cache_dir=hf_cache_dir,
            local_dir=local_dir_path,
            id_column=id_column,
            embedding_column=embedding_column,
            filter_ids=filter_ids,
        )

        id_to_emb: Dict[str, torch.Tensor] = {
            str(eid): e if isinstance(e, torch.Tensor)
            else torch.as_tensor(e, dtype=torch.float32)
            for eid, e in zip(ids, embs)
        }
        return cls(id_to_emb)

    # ------------------------------------------------------------------ #
    # From EmbeddingArchive
    # ------------------------------------------------------------------ #
    @classmethod
    def from_archive(
        cls,
        archive: "EmbeddingArchive",
        filter_ids: Optional[Sequence[str]] = None,
    ) -> "InMemoryEmbeddingStore":
        ids, embs = archive.load_all(filter_ids=filter_ids)
        id_to_emb: Dict[str, torch.Tensor] = {
            str(eid): e if isinstance(e, torch.Tensor)
            else torch.as_tensor(e, dtype=torch.float32)
            for eid, e in zip(ids, embs)
        }
        return cls(id_to_emb)

class MemmapEmbeddingStore(BaseEmbeddingStore):
    """
    Dense embedding store backed by a NumPy memmap and a JSON index.
    """

    def __init__(self, data_path: Path, index_path: Path) -> None:
        data_path = Path(data_path)
        index_path = Path(index_path)

        if not data_path.exists() or not index_path.exists():
            raise FileNotFoundError(
                f"MemmapEmbeddingStore: missing data={data_path} or index={index_path}"
            )

        with index_path.open("r", encoding="utf-8") as f:
            self.id_to_idx: Dict[str, int] = json.load(f)

        mm = np.load(data_path, mmap_mode="r")
        if mm.ndim != 2:
            raise ValueError(
                f"MemmapEmbeddingStore: expected 2D array [N, D], got {mm.shape}"
            )
        if not np.issubdtype(mm.dtype, np.floating):
            raise ValueError(
                f"MemmapEmbeddingStore: expected float dtype, got {mm.dtype}"
            )

        self.data_path = data_path
        self.index_path = index_path
        self.mm = mm
        super().__init__(embedding_dim=mm.shape[1])

    def get_batch(self, ids: Sequence[str]) -> torch.Tensor:
        idxs: List[int] = []
        for eid in ids:
            idx = self.id_to_idx.get(eid)
            if idx is None:
                raise KeyError(f"Embedding not found for id={eid}")
            idxs.append(idx)

        if not idxs:
            return torch.empty(0, self.embedding_dim, dtype=torch.float32)

        arr = self.mm[idxs]
        return torch.from_numpy(arr)

    # ---- existing load_existing unchanged ---- #

    @classmethod
    def build_from_dataset(
        cls,
        *,
        out_dir: Path,
        base_name: str = "embeddings",
        hf_repo_id: Optional[str] = None,
        hf_config_name: Optional[str] = None,
        hf_split: Optional[str] = "train",
        hf_cache_dir: Optional[str] = None,
        local_dir: Optional[Union[str, Path]] = None,
        id_column: str = "protein_id",
        embedding_column: str = "embedding",
        filter_ids: Optional[Sequence[str]] = None,
        overwrite: bool = False,
    ) -> "MemmapEmbeddingStore":
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        data_path = out_dir / f"{base_name}.npy"
        index_path = out_dir / f"{base_name}_index.json"

        if (data_path.exists() or index_path.exists()) and not overwrite:
            raise FileExistsError(
                f"MemmapEmbeddingStore '{base_name}' already exists in {out_dir}. "
                "Pass overwrite=True to rebuild."
            )

        local_dir_path = Path(local_dir) if local_dir is not None else None

        ids, embs = BaseEmbeddingStore.collect_dense_embeddings(
            hf_repo_id=hf_repo_id,
            hf_config_name=hf_config_name,
            hf_split=hf_split,
            hf_cache_dir=hf_cache_dir,
            local_dir=local_dir_path,
            id_column=id_column,
            embedding_column=embedding_column,
            filter_ids=filter_ids,
        )

        store = build_memmap_from_tensors(
            ids=ids,
            embs=embs,
            out_dir=out_dir,
            base_name=base_name,
            overwrite=True,
        )
        return store

    @classmethod
    def build_from_archive(
        cls,
        *,
        archive: "EmbeddingArchive",
        out_dir: Path,
        base_name: str = "embeddings",
        filter_ids: Optional[Sequence[str]] = None,
        overwrite: bool = False,
    ) -> "MemmapEmbeddingStore":
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        data_path = out_dir / f"{base_name}.npy"
        index_path = out_dir / f"{base_name}_index.json"

        if (data_path.exists() or index_path.exists()) and not overwrite:
            raise FileExistsError(
                f"MemmapEmbeddingStore '{base_name}' already exists in {out_dir}. "
                "Pass overwrite=True to rebuild."
            )

        ids, embs = archive.load_all(filter_ids=filter_ids)

        store = build_memmap_from_tensors(
            ids=ids,
            embs=embs,
            out_dir=out_dir,
            base_name=base_name,
            overwrite=True,
        )
        return store

    @classmethod
    def load_existing(
        cls,
        *,
        out_dir: Path,
        base_name: str = "default",
    ) -> "MemmapEmbeddingStore":
        out_dir = Path(out_dir)
        data_path = out_dir / f"{base_name}.npy"
        index_path = out_dir / f"{base_name}_index.json"

        return cls(data_path=data_path, index_path=index_path)



def build_memmap_from_tensors(
    ids: Sequence[str],
    embs: Sequence[torch.Tensor],
    out_dir: Path | str,
    base_name: str = "embeddings",
    overwrite: bool = False,
) -> MemmapEmbeddingStore:
    """
    Build a memmap embedding matrix + index from in-memory tensors.

    Files written:
      - <out_dir>/<base_name>.npy          (float32, shape [N, D])
      - <out_dir>/<base_name>_index.json   ({id: row_index})

    Returns a MemmapEmbeddingStore pointing at the created files.
    """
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
            f"build_memmap_from_tensors: len(ids)={len(ids)} != len(embs)={len(embs)}"
        )
    if not embs:
        raise ValueError("build_memmap_from_tensors: got empty embeddings list.")

    # Determine embedding dimension
    first = next((e for e in embs if isinstance(e, torch.Tensor) and e.numel() > 0), None)
    if first is None:
        raise ValueError("build_memmap_from_tensors: all embeddings are empty.")
    if first.dim() != 1:
        raise ValueError(
            f"build_memmap_from_tensors: expected 1D embeddings, got dim={first.dim()} "
            f"for first non-empty tensor with shape={tuple(first.shape)}"
        )

    N = len(embs)
    D = first.shape[0]

    mm = open_memmap(data_path, mode="w+", dtype=np.float32, shape=(N, D))

    for i, e in enumerate(embs):
        if not isinstance(e, torch.Tensor):
            e = torch.as_tensor(e, dtype=torch.float32)
        if e.dim() != 1:
            raise ValueError(
                f"Embedding at index {i} is not 1D, got shape={tuple(e.shape)}"
            )
        if e.shape[0] != D:
            raise ValueError(
                f"Embedding dim mismatch at index {i}: expected {D}, got {e.shape[0]}"
            )

        mm[i] = e.detach().cpu().numpy().astype(np.float32)

    mm.flush()

    id_to_idx = {str(eid): i for i, eid in enumerate(ids)}
    with index_path.open("w", encoding="utf-8") as f:
        json.dump(id_to_idx, f)

    return MemmapEmbeddingStore(data_path=data_path, index_path=index_path)


if __name__ == "__main__":
    # Some quick smoke tests (protein-style usage).
    protein_ids = ["E1JHS8", "A0A286YAI0"]

    # Test in-memory build from HF (protein embeddings)
    store = InMemoryEmbeddingStore.from_dataset(
        hf_repo_id="gokceuludogan/profuse-embeddings-cafa5-esm2-8m-all",
        hf_config_name=None,
        hf_split="train",
        id_column="protein_id",
        embedding_column="embedding",
        # filter_ids=protein_ids,
    )
    batch_embs = store.get_batch(protein_ids)
    print("InMemory HF:", batch_embs.shape)  # should be (2, d) if both IDs exist

    # Test in-memory build from local dataset
    store = InMemoryEmbeddingStore.from_dataset(
        local_dir=Path("data/embeddings/profuse-blastknn-esm1b-all"),
        id_column="protein_id",
        embedding_column="embedding",
        # filter_ids=protein_ids,
    )
    batch_embs = store.get_batch(protein_ids)
    print("InMemory local:", batch_embs.shape)

    # Test memmap build from local dataset
    store = MemmapEmbeddingStore.build_from_dataset(
        local_dir="data/embeddings/profuse-blastknn-esm1b-all",
        out_dir=Path("data/embedding_store/profuse-blastknn-esm1b-all"),
        id_column="protein_id",
        embedding_column="embedding",
        # filter_ids=protein_ids,
        overwrite=True,
    )
    batch_embs = store.get_batch(protein_ids)
    print("Memmap build+load local:", batch_embs.shape)

    # Test loading existing memmap
    store = MemmapEmbeddingStore.load_existing(
        out_dir=Path("data/embedding_store/profuse-blastknn-esm1b-all"),
        base_name="embeddings",
    )
    batch_embs = store.get_batch(protein_ids)
    print("Memmap load_existing:", batch_embs.shape)

