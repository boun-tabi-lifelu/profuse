import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import logging
import numpy as np
import torch

from profuse.features.precomputed_store import BaseEmbeddingStore

try: 
    import h5py
except ImportError:
    h5py = None  # type: ignore

try: 
    import lmdb
except ImportError:
    lmdb = None  # type: ignore


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# --------------------------------------------------------------------------- #
# Constants / dataclasses
# --------------------------------------------------------------------------- #

MANIFEST_SHARDS_KEY = "shards"
MANIFEST_EMB_DIM_KEY = "embedding_dim"
MANIFEST_LEVEL_KEY = "level"

SHARD_IDS_KEY = "ids"
SHARD_EMBS_KEY = "embeddings"

INDEX_FILENAME = "index.json"


@dataclass(frozen=True)
class ResidueShardManifest:
    """
    Parsed manifest for residue-level shards.

    Expected JSON structure:
      {
        "model_name": "...",
        "embedding_dim": 1280,
        "level": "residue",
        "shards": [
          "shard_000.pt",
          ...
        ]
      }
    """
    path: Path
    embedding_dim: int
    level: str
    shard_names: List[str]


def _load_manifest(manifest_path: Path) -> ResidueShardManifest:
    """
    Load and validate a residue shard manifest.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    try:
        shard_names = manifest[MANIFEST_SHARDS_KEY]
    except KeyError as exc:
        raise ValueError(
            f"Manifest at {manifest_path} must contain key '{MANIFEST_SHARDS_KEY}'."
        ) from exc

    if not shard_names:
        raise ValueError(
            f"Manifest at {manifest_path} has empty '{MANIFEST_SHARDS_KEY}' list."
        )

    if MANIFEST_EMB_DIM_KEY not in manifest:
        raise ValueError(
            f"Manifest at {manifest_path} must contain key '{MANIFEST_EMB_DIM_KEY}'."
        )

    embedding_dim = int(manifest[MANIFEST_EMB_DIM_KEY])
    level = manifest.get(MANIFEST_LEVEL_KEY, "residue")

    return ResidueShardManifest(
        path=manifest_path,
        embedding_dim=embedding_dim,
        level=level,
        shard_names=list(shard_names),
    )


# --------------------------------------------------------------------------- #
# Internal iterator over residue shards (archival format)
# --------------------------------------------------------------------------- #


def _iter_residue_shards(
    manifest_path: Path,
    shard_root: Optional[Path] = None,
    filter_ids: Optional[Sequence[str]] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """
    Iterate over all residue-level embeddings in shards listed in manifest.

    Manifest JSON is parsed via `_load_manifest`.

    Each shard .pt is expected to contain:
      {
        "ids": List[str],
        "embeddings": List[Tensor[L_i, D]]  # ragged sequence
      }

    Yields:
        (protein_id, Tensor[L_i, D]) for each protein, optionally
        filtered by `filter_ids`.
    """
    manifest = _load_manifest(manifest_path)

    wanted = set(filter_ids) if filter_ids is not None else None
    root = Path(shard_root) if shard_root is not None else manifest.path.parent

    for shard_rel in manifest.shard_names:
        logger.info(f"Loading residue shard: {shard_rel}...")
        shard_path = (root / shard_rel).resolve()
        if not shard_path.exists():
            raise FileNotFoundError(f"Shard file not found: {shard_path}")

        shard = torch.load(shard_path, map_location="cpu")
        if SHARD_IDS_KEY not in shard or SHARD_EMBS_KEY not in shard:
            raise ValueError(
                f"Residue shard {shard_path} must contain '{SHARD_IDS_KEY}' and "
                f"'{SHARD_EMBS_KEY}' keys."
            )

        shard_ids = shard[SHARD_IDS_KEY]
        shard_embs = shard[SHARD_EMBS_KEY]

        if isinstance(shard_embs, torch.Tensor):
            raise ValueError(
                "Residue shard must store a list of (L_i, D) tensors; "
                f"got a single tensor with shape {tuple(shard_embs.shape)} in {shard_path}"
            )

        if not isinstance(shard_embs, (list, tuple)):
            raise TypeError(
                f"Shard 'embeddings' must be list/tuple for residue-level data, "
                f"got {type(shard_embs)} in {shard_path}"
            )

        if len(shard_ids) != len(shard_embs):
            raise ValueError(
                f"Shard {shard_path}: mismatch between ids ({len(shard_ids)}) "
                f"and embeddings ({len(shard_embs)})."
            )

        for pid, e in zip(shard_ids, shard_embs):
            if wanted is not None and pid not in wanted:
                continue

            e = torch.as_tensor(e, dtype=torch.float32)
            if e.ndim != 2:
                raise ValueError(
                    f"Residue embeddings for {pid} must be 2D (L_i, D), "
                    f"got shape {tuple(e.shape)} in {shard_path}"
                )

            if e.shape[1] != manifest.embedding_dim:
                raise ValueError(
                    f"Shard {shard_path}: embedding_dim mismatch for {pid}, "
                    f"expected D={manifest.embedding_dim}, got {e.shape[1]}"
                )

            yield pid, e


# --------------------------------------------------------------------------- #
# Residue shard store (runtime, local only)
# --------------------------------------------------------------------------- #


class ResidueShardStore(BaseEmbeddingStore):
    """
    Residue-level store backed by local shards.

    Runtime view of the archival format defined by `_iter_residue_shards`,
    with a precomputed index for fast lookup and a small shard cache.

    Expected files in `manifest_path.parent`:
      - manifest.json:
          {
            "model_name": "...",
            "embedding_dim": 1280,
            "level": "residue",
            "shards": ["shard_000.pt", ...]
          }

      - index.json:
          [
            {"id": "P12345", "shard": "shard_000.pt", "local_idx": 0},
            ...
          ]

    The index is typically built once offline when you generate embeddings.
    At runtime we only:
      - look up id -> (shard_path, local_idx),
      - lazily load shards with a small FIFO cache.
    """

    def __init__(
        self,
        manifest_path: Path,
        max_cached_shards: int = 2,
    ) -> None:
        manifest = _load_manifest(manifest_path)

        self.manifest_path = manifest.path
        self.shard_root = self.manifest_path.parent
        self.shard_names: List[str] = manifest.shard_names
        self.embedding_dim: int = int(manifest.embedding_dim)
        self.level: str = manifest.level

        super().__init__(embedding_dim=self.embedding_dim)

        self.max_cached_shards = int(max_cached_shards)
        # shard_path -> {protein_id: Tensor[L_i, D]}
        self._cache: "OrderedDict[Path, Dict[str, torch.Tensor]]" = OrderedDict()

        # protein_id -> (shard_path, local_idx)
        self._id_to_loc: Dict[str, Tuple[Path, int]] = {}
        self._load_index()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _load_index(self) -> None:
        """
        Load a prebuilt index from shard_root / index.json.

        Index format (JSON list):
          {
            "id": "P12345",           # or "protein_id" (both accepted)
            "shard": "shard_000.pt",
            "local_idx": 0
          }
        """
        index_path = self.shard_root / INDEX_FILENAME
        if not index_path.exists():
            raise FileNotFoundError(
                f"ResidueShardStore expects a precomputed index at {index_path}.\n"
                "Build it at embedding generation time for fast lookup."
            )

        with index_path.open("r", encoding="utf-8") as f:
            entries = json.load(f)

        for entry in entries:
            pid = entry.get("id") or entry.get("protein_id")
            if pid is None:
                raise ValueError(
                    f"Index entry missing 'id'/'protein_id' field: {entry}"
                )
            shard_rel = entry["shard"]
            local_idx = int(entry["local_idx"])

            if pid in self._id_to_loc:
                logger.warning(f"Duplicate id in index: {pid}")
                #raise ValueError(f"Duplicate id in index: {pid}")

            shard_path = (self.shard_root / shard_rel).resolve()
            self._id_to_loc[pid] = (shard_path, local_idx)

    def _evict_if_needed(self) -> None:
        """
        Simple FIFO eviction for the shard cache.
        """
        if len(self._cache) <= self.max_cached_shards:
            return

        # pop from the front (oldest)
        self._cache.popitem(last=False)

    def _load_shard(self, shard_path: Path) -> Dict[str, torch.Tensor]:
        """
        Load a shard file and return mapping: protein_id -> Tensor[L_i, D].

        Uses an OrderedDict as a small FIFO cache to avoid constant reloads.
        """
        shard_path = Path(shard_path)

        if shard_path in self._cache:
            # Move to the end to mark as most recently used
            pid_to_emb = self._cache.pop(shard_path)
            self._cache[shard_path] = pid_to_emb
            return pid_to_emb

        shard = torch.load(shard_path, map_location="cpu")
        if SHARD_IDS_KEY not in shard or SHARD_EMBS_KEY not in shard:
            raise ValueError(
                f"Residue shard {shard_path} must contain '{SHARD_IDS_KEY}' and "
                f"'{SHARD_EMBS_KEY}' keys."
            )

        shard_ids = shard[SHARD_IDS_KEY]
        shard_embs = shard[SHARD_EMBS_KEY]

        if isinstance(shard_embs, torch.Tensor):
            raise ValueError(
                f"Shard {shard_path} appears to contain dense tensor embeddings; "
                "ResidueShardStore expects a list of (L_i, D) tensors."
            )

        if len(shard_ids) != len(shard_embs):
            raise ValueError(
                f"Shard {shard_path}: mismatch between ids ({len(shard_ids)}) "
                f"and embeddings ({len(shard_embs)})."
            )

        shard_list: List[torch.Tensor] = [
            torch.as_tensor(e, dtype=torch.float32) for e in shard_embs
        ]

        # Validate dimensions once
        for pid, emb in zip(shard_ids, shard_list):
            if emb.ndim != 2:
                raise ValueError(
                    f"Shard {shard_path}: residue embedding for {pid} "
                    f"must be 2D (L_i, D), got shape={tuple(emb.shape)}"
                )
            if emb.shape[1] != self.embedding_dim:
                raise ValueError(
                    f"Shard {shard_path}: dim mismatch for {pid}, "
                    f"expected D={self.embedding_dim}, got {emb.shape[1]}"
                )

        pid_to_emb = {pid: emb for pid, emb in zip(shard_ids, shard_list)}

        # Insert into cache as most recently used
        self._cache[shard_path] = pid_to_emb
        self._evict_if_needed()

        return pid_to_emb

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def has_id(self, protein_id: str) -> bool:
        return protein_id in self._id_to_loc

    def get(self, protein_id: str) -> torch.Tensor:
        if protein_id not in self._id_to_loc:
            raise KeyError(f"id '{protein_id}' not found in residue shards")

        shard_path, _ = self._id_to_loc[protein_id]
        pid_to_emb = self._load_shard(shard_path)
        return pid_to_emb[protein_id]  # (L_i, D)

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        """
        Return a ragged list of residue embeddings:
          [ Tensor[L_1, D], Tensor[L_2, D], ... ]
        """
        shard_to_ids: Dict[Path, List[str]] = {}
        for pid in ids:
            if pid not in self._id_to_loc:
                raise KeyError(f"id '{pid}' not found in residue shards")
            shard_path, _ = self._id_to_loc[pid]
            shard_to_ids.setdefault(shard_path, []).append(pid)

        pid_to_emb: Dict[str, torch.Tensor] = {}
        for shard_path, shard_ids in shard_to_ids.items():
            shard_map = self._load_shard(shard_path)
            for pid in shard_ids:
                pid_to_emb[pid] = shard_map[pid]

        return [pid_to_emb[pid] for pid in ids]


# --------------------------------------------------------------------------- #
# Residue memmap store (training-optimized, local only)
# --------------------------------------------------------------------------- #


class ResidueMemmapStore(BaseEmbeddingStore):
    """
    Memory-mapped store for residue-level embeddings.

    Disk layout:
      - <base>.npy  : float32 [total_residues, D]
      - <base>_index.json :
          {
            "embedding_dim": D,
            "total_residues": int,
            "dtype": "float32",
            "index": {
              protein_id: {"offset": int, "length": int},
              ...
            }
          }

    Each protein i uses a contiguous slice:
      memmap[offset : offset + length]  ->  (L_i, D)
    """

    INDEX_FILENAME_TEMPLATE = "{base}_index.json"
    MEMMAP_FILENAME_TEMPLATE = "{base}.npy"

    def __init__(
        self,
        data_path: Path,
        index: Dict[str, Tuple[int, int]],
        embedding_dim: int,
        total_residues: int,
        dtype: np.dtype = np.float32,
        coalesce_max_gap_residues: int = 0, #8192,
    ) -> None:
        self.data_path = Path(data_path)
        self.index = index
        self.embedding_dim = int(embedding_dim)
        self.total_residues = int(total_residues)
        self.dtype = np.dtype(dtype)
        self.coalesce_max_gap_residues = max(0, int(coalesce_max_gap_residues))

        super().__init__(embedding_dim=self.embedding_dim)

        # lazy memmap
        self._memmap: Optional[np.memmap] = None
        # lazy file descriptor for _read_rows, reopened after fork
        self._fd: Optional[int] = None
        self._fd_pid: Optional[int] = None

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _read_rows(self, start: int, end: int) -> np.ndarray:
        """Rows [start, end) as a writable (end - start, D) array, read with pread.

        Copying out of the memmap page-faults the file in small pieces, one at a
        time per reader; when the file is not in the page cache, a single pread
        per slab is several times faster.
        """
        if self._fd is None or self._fd_pid != os.getpid():
            if not self.data_path.exists():
                raise FileNotFoundError(
                    f"Memmap file not found: {self.data_path}. "
                    "Build the cache from shards first."
                )
            self._fd = os.open(self.data_path, os.O_RDONLY)
            self._fd_pid = os.getpid()
        row_bytes = self.embedding_dim * self.dtype.itemsize
        buf = bytearray((end - start) * row_bytes)
        view = memoryview(buf)
        done = 0
        while done < len(buf):
            n = os.preadv(self._fd, [view[done:]], start * row_bytes + done)
            if n <= 0:
                raise EOFError(f"Short read from {self.data_path} at row {start}.")
            done += n
        return np.frombuffer(buf, dtype=self.dtype).reshape(end - start, self.embedding_dim)

    @property
    def memmap(self) -> np.memmap:
        if self._memmap is None:
            if not self.data_path.exists():
                raise FileNotFoundError(
                    f"Memmap file not found: {self.data_path}. "
                    "Build the cache from shards first."
                )

            self._memmap = np.memmap(
                self.data_path,
                mode="r",
                dtype=self.dtype,
                shape=(self.total_residues, self.embedding_dim),
            )
        return self._memmap

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self.index)

    def has_id(self, protein_id: str) -> bool:
        return protein_id in self.index

    def get(self, protein_id: str) -> torch.Tensor:
        if protein_id not in self.index:
            raise KeyError(f"id '{protein_id}' not found in ResidueMemmapStore index")

        offset, length = self.index[protein_id]
        return torch.from_numpy(self._read_rows(offset, offset + length))  # (L_i, D)

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        missing = [pid for pid in ids if pid not in self.index]
        if missing:
            logger.warning(
                "ResidueMemmapStore: %d ids missing from index; returning empty "
                "zero residue embeddings for now. First missing id: %s",
                len(missing),
                missing[0],
            )
            zero = torch.from_numpy(
                np.zeros((0, self.embedding_dim), dtype=self.dtype)
            )
            return [
                self.get(pid) if pid in self.index else zero.clone()
                for pid in ids
            ]

        locations = [
            (out_idx, pid, int(self.index[pid][0]), int(self.index[pid][1]))
            for out_idx, pid in enumerate(ids)
        ]
        locations.sort(key=lambda item: item[2])

        out: List[Optional[torch.Tensor]] = [None] * len(ids)
        group: List[Tuple[int, str, int, int]] = []
        group_start = 0
        group_end = 0

        def flush_group() -> None:
            if not group:
                return
            slab = self._read_rows(group_start, group_end)
            slab_tensor = torch.from_numpy(slab)
            for out_idx, _pid, offset, length in group:
                rel = offset - group_start
                out[out_idx] = slab_tensor[rel : rel + length]

        for item in locations:
            _out_idx, _pid, offset, length = item
            end = offset + length
            if not group:
                group = [item]
                group_start = offset
                group_end = end
                continue

            if offset <= group_end + self.coalesce_max_gap_residues:
                group.append(item)
                group_end = max(group_end, end)
                continue

            flush_group()
            group = [item]
            group_start = offset
            group_end = end

        flush_group()

        if any(tensor is None for tensor in out):
            raise RuntimeError("ResidueMemmapStore failed to materialize a full batch.")

        return [tensor for tensor in out if tensor is not None]

    # ------------------------------------------------------------------ #
    # Build from local shards (manifest + .pt files)
    # ------------------------------------------------------------------ #
    @classmethod
    def build_from_shards(
        cls,
        manifest_path: Path,
        out_dir: Path,
        base_name: str = "residue_embeddings",
        filter_ids: Optional[Sequence[str]] = None,
        overwrite: bool = False,
    ) -> "ResidueMemmapStore":
        """
        Build a residue-level memmap from local shard files listed in manifest.

        Input shards must match the archival format used by `_iter_residue_shards`.
        """
        logger.info(f"Building ResidueMemmapStore from shards listed in {manifest_path}...")
        manifest_path = Path(manifest_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        memmap_path = out_dir / cls.MEMMAP_FILENAME_TEMPLATE.format(base=base_name)
        index_path = out_dir / cls.INDEX_FILENAME_TEMPLATE.format(base=base_name)

        if (memmap_path.exists() or index_path.exists()) and not overwrite:
            raise FileExistsError(
                f"Residue memmap '{base_name}' already exists in {out_dir}. "
                "Pass overwrite=True to rebuild."
            )

        # First pass: compute total_residues + embedding_dim
        total_residues = 0
        embedding_dim: Optional[int] = None

        for pid, e in _iter_residue_shards(
            manifest_path=manifest_path,
            shard_root=None,
            filter_ids=filter_ids,
        ):
            L_i, D = e.shape
            if embedding_dim is None:
                embedding_dim = D
            elif embedding_dim != D:
                raise ValueError(
                    f"Inconsistent residue embedding_dim: existing={embedding_dim}, "
                    f"current={D} for protein_id={pid}"
                )
            total_residues += L_i

        if embedding_dim is None:
            raise ValueError(
                "No residue embeddings found when building ResidueMemmapStore. "
                "Check filter_ids / manifest."
            )

        # Allocate memmap
        mm = np.memmap(
            memmap_path,
            mode="w+",
            dtype=np.float32,
            shape=(total_residues, embedding_dim),
        )

        # Second pass: fill memmap + build index
        index: Dict[str, Tuple[int, int]] = {}
        cursor = 0

        for pid, e in _iter_residue_shards(
            manifest_path=manifest_path,
            shard_root=None,
            filter_ids=filter_ids,
        ):
            L_i, D = e.shape
            mm[cursor : cursor + L_i] = e.numpy()
            index[pid] = (cursor, L_i)
            cursor += L_i

        if cursor != total_residues:
            raise RuntimeError(
                f"ResidueMemmapStore internal error: cursor={cursor}, "
                f"expected total_residues={total_residues}"
            )

        mm.flush()
        del mm

        # Write index JSON
        meta = {
            "embedding_dim": embedding_dim,
            "total_residues": total_residues,
            "dtype": "float32",
            "index": {pid: {"offset": off, "length": length} for pid, (off, length) in index.items()},
        }
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return cls.load_existing(out_dir=out_dir, base_name=base_name)

    @classmethod
    def load_existing(
        cls,
        out_dir: Path,
        base_name: str = "residue_embeddings",
    ) -> "ResidueMemmapStore":
        out_dir = Path(out_dir)
        memmap_path = out_dir / cls.MEMMAP_FILENAME_TEMPLATE.format(base=base_name)
        index_path = out_dir / cls.INDEX_FILENAME_TEMPLATE.format(base=base_name)

        if not memmap_path.exists():
            raise FileNotFoundError(f"Memmap file not found: {memmap_path}")
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")

        with index_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        embedding_dim = int(meta["embedding_dim"])
        total_residues = int(meta["total_residues"])
        index_json = meta["index"]

        index: Dict[str, Tuple[int, int]] = {
            pid: (int(v["offset"]), int(v["length"])) for pid, v in index_json.items()
        }

        return cls(
            data_path=memmap_path,
            index=index,
            embedding_dim=embedding_dim,
            total_residues=total_residues,
            dtype=np.float32,
        )


class ResidueTensorStore(BaseEmbeddingStore):
    """CPU RAM tensor-backed residue store loaded from a memmap layout."""

    def __init__(
        self,
        embeddings: torch.Tensor,
        index: Dict[str, Tuple[int, int]],
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(
                f"ResidueTensorStore expected 2D embeddings, got {tuple(embeddings.shape)}"
            )
        self.embeddings = embeddings.contiguous()
        self.index = index
        super().__init__(embedding_dim=int(self.embeddings.shape[1]))

    def __len__(self) -> int:
        return len(self.index)

    def has_id(self, protein_id: str) -> bool:
        return protein_id in self.index

    def get(self, protein_id: str) -> torch.Tensor:
        if protein_id not in self.index:
            raise KeyError(f"id '{protein_id}' not found in ResidueTensorStore index")
        offset, length = self.index[protein_id]
        return self.embeddings[offset : offset + length]

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        missing = [pid for pid in ids if pid not in self.index]
        if missing:
            logger.warning(
                "ResidueTensorStore: %d ids missing from index; returning empty "
                "zero residue embeddings for now. First missing id: %s",
                len(missing),
                missing[0],
            )
            zero = self.embeddings.new_zeros((0, self.embedding_dim))
            return [
                self.get(pid) if pid in self.index else zero.clone()
                for pid in ids
            ]
        return [self.get(pid) for pid in ids]

    @classmethod
    def load_from_memmap(
        cls,
        out_dir: Path,
        base_name: str = "residue_embeddings",
        ram_dtype: str = "float32",
    ) -> "ResidueTensorStore":
        memmap_store = ResidueMemmapStore.load_existing(out_dir=out_dir, base_name=base_name)
        dtype_name = str(ram_dtype).lower()
        dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if dtype_name not in dtype_map:
            raise ValueError(
                f"Unsupported ram_dtype={ram_dtype!r}; expected one of {sorted(dtype_map)}"
            )

        logger.info(
            "Loading residue memmap into CPU RAM: path=%s shape=(%d, %d) source_dtype=%s ram_dtype=%s",
            memmap_store.data_path,
            memmap_store.total_residues,
            memmap_store.embedding_dim,
            memmap_store.dtype,
            dtype_name,
        )
        
        arr = np.asarray(memmap_store.memmap)
        target_dtype = dtype_map[dtype_name]

        if target_dtype == torch.float32:
            arr = np.array(arr, dtype=np.float32, copy=True)
            embeddings = torch.from_numpy(arr)
        elif target_dtype == torch.float16:
            arr = np.array(arr, dtype=np.float16, copy=True)
            embeddings = torch.from_numpy(arr)
        elif target_dtype == torch.bfloat16:
            arr = np.array(arr, dtype=np.float32, copy=True)
            embeddings = torch.from_numpy(arr).to(dtype=torch.bfloat16)
        else:
            raise ValueError(f"Unsupported target dtype: {target_dtype}")

        logger.info(
            "Loaded residue embeddings into CPU RAM: %.1f GiB",
            embeddings.numel() * embeddings.element_size() / 1024**3,
        )
        return cls(embeddings=embeddings, index=memmap_store.index)


class ResidueHDF5Store(BaseEmbeddingStore):
    """
    HDF5 store for residue-level embeddings.

    Layout:
      /embeddings  float32 [total_residues, D] (extendable)
      /ids         vlen str [n_proteins]
      /offsets     int64    [n_proteins]
      /lengths     int32    [n_proteins]

    Random access:
      id -> i -> (offsets[i], lengths[i]) -> slice embeddings
    """

    def __init__(self, h5_path: Path) -> None:
        if h5py is None:
            raise ImportError("h5py is required for ResidueHDF5Store. pip install h5py")

        self.h5_path = Path(h5_path)
        if not self.h5_path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {self.h5_path}")

        with h5py.File(self.h5_path, "r") as f:
            if "embeddings" not in f or "ids" not in f or "offsets" not in f or "lengths" not in f:
                raise ValueError(f"Invalid HDF5 layout in {self.h5_path}")
            emb = f["embeddings"]
            self.embedding_dim = int(emb.shape[1])
            self.level = f.attrs.get("level", "residue")

            ids = f["ids"][:]
            # h5py may return bytes
            ids = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in ids]
            self._id_to_i: Dict[str, int] = {pid: i for i, pid in enumerate(ids)}

        self._h5 = None
        self._h5_pid: Optional[int] = None
        super().__init__(embedding_dim=self.embedding_dim)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_h5_pid"] = None
        return state

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
            self._h5_pid = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def h5(self):
        pid = os.getpid()
        if self._h5 is None or self._h5_pid != pid:
            if self._h5 is not None:
                self._h5.close()
            self._h5 = h5py.File(self.h5_path, "r")
            self._h5_pid = pid
        return self._h5

    def __len__(self) -> int:
        return len(self._id_to_i)

    def has_id(self, protein_id: str) -> bool:
        return protein_id in self._id_to_i

    def get(self, protein_id: str) -> torch.Tensor:
        if protein_id not in self._id_to_i:
            raise KeyError(f"id '{protein_id}' not found in HDF5 store")

        i = self._id_to_i[protein_id]
        f = self.h5
        off = int(f["offsets"][i])
        ln = int(f["lengths"][i])
        arr = f["embeddings"][off : off + ln]  # (L, D), numpy
        return torch.from_numpy(np.array(arr, copy=True))  # copy out of h5py

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        missing = [pid for pid in ids if pid not in self._id_to_i]
        if missing:
            raise KeyError(f"{len(missing)} ids not found in HDF5 store. First: {missing[0]}")

        out: List[torch.Tensor] = []
        f = self.h5
        offsets = f["offsets"]
        lengths = f["lengths"]
        emb = f["embeddings"]
        for pid in ids:
            i = self._id_to_i[pid]
            off = int(offsets[i])
            ln = int(lengths[i])
            arr = emb[off : off + ln]
            out.append(torch.from_numpy(np.array(arr, copy=True)))
        return out

    @classmethod
    def build_from_shards(
        cls,
        manifest_path: Path,
        out_path: Path,
        *,
        filter_ids: Optional[Sequence[str]] = None,
        overwrite: bool = False,
        compression: Optional[str] = "lzf",
        chunk_rows: int = 8192,
    ) -> "ResidueHDF5Store":
        """
        One-pass build: append to extendable embeddings dataset.
        """
        if h5py is None:
            raise ImportError("h5py is required. pip install h5py")

        out_path = Path(out_path)
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"{out_path} exists. Pass overwrite=True to rebuild.")

        # Load embedding_dim + level from manifest (optional but recommended)
        manifest = _load_manifest(Path(manifest_path))
        D = int(manifest.embedding_dim)
        level = manifest.level

        # HDF5 vlen string dtype
        vlen_str = h5py.string_dtype(encoding="utf-8")

        # Create file + datasets
        with h5py.File(out_path, "w") as f:
            f.attrs["embedding_dim"] = D
            f.attrs["level"] = level

            emb_ds = f.create_dataset(
                "embeddings",
                shape=(0, D),
                maxshape=(None, D),
                dtype=np.float32,
                chunks=(max(1, chunk_rows), D),
                compression=compression,
            )
            ids_ds = f.create_dataset("ids", shape=(0,), maxshape=(None,), dtype=vlen_str)
            off_ds = f.create_dataset("offsets", shape=(0,), maxshape=(None,), dtype=np.int64)
            len_ds = f.create_dataset("lengths", shape=(0,), maxshape=(None,), dtype=np.int32)

            cursor = 0
            n = 0

            for pid, e in _iter_residue_shards(manifest_path=Path(manifest_path), shard_root=None, filter_ids=filter_ids):
                e = torch.as_tensor(e, dtype=torch.float32)
                if e.ndim != 2 or e.shape[1] != D:
                    raise ValueError(f"Bad embedding shape for {pid}: {tuple(e.shape)} expected (*,{D})")
                L = int(e.shape[0])

                # append embeddings
                emb_ds.resize((cursor + L, D))
                emb_ds[cursor : cursor + L] = e.cpu().numpy()

                # append index row
                ids_ds.resize((n + 1,))
                off_ds.resize((n + 1,))
                len_ds.resize((n + 1,))
                ids_ds[n] = pid
                off_ds[n] = cursor
                len_ds[n] = L

                cursor += L
                n += 1

            f.flush()

        return cls(out_path)


class ResiduePTFileStore(BaseEmbeddingStore):
    """
    Residue-level embedding store backed by one ``.pt`` file per protein.

    Disk layout:
      - manifest.json:
          {
            "embedding_dim": D,
            "level": "residue",
            "index": {"P12345": "P1/P12345.pt", ...}
          }
      - <prefix>/<protein_id>.pt tensors with shape [L, D]
    """

    MANIFEST_FILENAME = "manifest.json"

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        manifest_path = self.root_dir / self.MANIFEST_FILENAME
        if not manifest_path.exists():
            raise FileNotFoundError(f"PT residue store manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        self.embedding_dim = int(manifest["embedding_dim"])
        self.level = manifest.get("level", "residue")
        self.index: Dict[str, str] = dict(manifest["index"])
        self._id_set = set(self.index)
        super().__init__(embedding_dim=self.embedding_dim)

    def __len__(self) -> int:
        return len(self.index)

    def has_id(self, protein_id: str) -> bool:
        return protein_id in self._id_set

    def get(self, protein_id: str) -> torch.Tensor:
        rel_path = self.index.get(protein_id)
        if rel_path is None:
            raise KeyError(f"id '{protein_id}' not found in PT residue store")

        path = self.root_dir / rel_path
        try:
            emb = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            emb = torch.load(path, map_location="cpu")

        emb = torch.as_tensor(emb, dtype=torch.float32)
        if emb.ndim != 2 or emb.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Bad embedding shape for {protein_id}: {tuple(emb.shape)}, "
                f"expected (*, {self.embedding_dim})"
            )
        return emb

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        return [self.get(pid) for pid in ids]

    @classmethod
    def load_existing(
        cls,
        out_dir: Path,
        base_name: str = "residue_embeddings",
    ) -> "ResiduePTFileStore":
        return cls(Path(out_dir) / f"{base_name}_pt")
    
def _encode_array_f32(arr: np.ndarray) -> bytes:
    """
    Store as: uint32 L, uint32 D, then raw float32 bytes.
    """
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D")

    L, D = arr.shape
    header = np.array([L, D], dtype=np.uint32).tobytes()
    return header + arr.tobytes(order="C")


def _decode_array_f32(buf: bytes) -> np.ndarray:
    header = np.frombuffer(buf[:8], dtype=np.uint32)
    L = int(header[0])
    D = int(header[1])
    data = np.frombuffer(buf[8:], dtype=np.float32)
    if data.size != L * D:
        raise ValueError(f"Corrupt LMDB value: expected {L*D} floats, got {data.size}")
    return data.reshape((L, D))


class ResidueLMDBStore(BaseEmbeddingStore):
    """
    LMDB store for residue-level embeddings.
    """

    META_KEY = b"__meta__"
    IDS_KEY = b"__ids__"  # optional: store list of ids for iteration

    def __init__(self, db_path: Path, *, readonly: bool = True, lock: bool = False) -> None:
        if lmdb is None:
            raise ImportError("lmdb is required for ResidueLMDBStore. pip install lmdb")

        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"LMDB path not found: {self.db_path}")

        self.readonly = bool(readonly)
        self.lock = bool(lock)
        self._env = None
        self._env_pid: Optional[int] = None

        with self.env.begin(write=False) as txn:
            meta_raw = txn.get(self.META_KEY)
            if meta_raw is None:
                raise ValueError("LMDB missing __meta__")
            meta = json.loads(meta_raw.decode("utf-8"))
            self.embedding_dim = int(meta["embedding_dim"])
            self.level = meta.get("level", "residue")

            ids_raw = txn.get(self.IDS_KEY)
            if ids_raw is not None:
                ids = json.loads(ids_raw.decode("utf-8"))
                self._ids = list(ids)
                self._id_set = set(self._ids)
            else:
                # If you didn’t store ids, has_id() still works via txn.get,
                # but iteration/len becomes expensive. Strongly recommended to store ids.
                self._ids = None
                self._id_set = None

        super().__init__(embedding_dim=self.embedding_dim)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_env"] = None
        state["_env_pid"] = None
        return state

    @property
    def env(self):
        pid = os.getpid()
        if self._env is None or self._env_pid != pid:
            if self._env is not None:
                self._env.close()
            self._env = lmdb.open(
                str(self.db_path),
                readonly=self.readonly,
                lock=self.lock,
                readahead=self.readonly,
                max_readers=256,
            )
            self._env_pid = pid
        return self._env

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
            self._env_pid = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


    def __len__(self) -> int:
        if self._ids is None:
            raise RuntimeError("LMDB store was built without __ids__; len() not available cheaply.")
        return len(self._ids)

    def has_id(self, protein_id: str) -> bool:
        if self._id_set is not None:
            return protein_id in self._id_set
        # fallback: probe DB
        k = protein_id.encode("utf-8")
        with self.env.begin(write=False) as txn:
            return txn.get(k) is not None

    def get(self, protein_id: str) -> torch.Tensor:
        k = protein_id.encode("utf-8")
        with self.env.begin(write=False) as txn:
            buf = txn.get(k)
        if buf is None:
            raise KeyError(f"id '{protein_id}' not found in LMDB store")
        arr = _decode_array_f32(buf)
        return torch.from_numpy(arr.copy())

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        with self.env.begin(write=False) as txn:
            for pid in ids:
                buf = txn.get(pid.encode("utf-8"))
                if buf is None:
                    raise KeyError(f"id '{pid}' not found in LMDB store")
                arr = _decode_array_f32(buf)
                out.append(torch.from_numpy(arr.copy()))
        return out

    @classmethod
    def build_from_shards(
        cls,
        manifest_path: Path,
        out_path: Path,
        *,
        filter_ids: Optional[Sequence[str]] = None,
        overwrite: bool = False,
        map_size_gb: float = 64.0,
        write_frequency: int = 2048,
    ) -> "ResidueLMDBStore":
        """
        One-pass build.

        map_size must be big enough. A rule of thumb:
          bytes ~= total_residues * D * 4 + overhead
        """
        if lmdb is None:
            raise ImportError("lmdb is required. pip install lmdb")

        out_path = Path(out_path)
        if out_path.exists():
            if overwrite:
                # LMDB is a directory or file depending on config; safest: refuse if non-empty dir
                # You can rm -rf it externally.
                raise FileExistsError(f"{out_path} exists; please delete it manually before overwrite rebuild.")
            else:
                raise FileExistsError(f"{out_path} exists. Pass overwrite=True (and delete manually) to rebuild.")

        manifest = _load_manifest(Path(manifest_path))
        D = int(manifest.embedding_dim)
        level = manifest.level

        env = lmdb.open(
            str(out_path),
            map_size=int(map_size_gb * (1024**3)),
            subdir=True,
            lock=True,
            sync=True,
            metasync=True,
            readahead=False,
            meminit=False,
            max_dbs=1,
        )

        ids_written: List[str] = []
        meta = {"embedding_dim": D, "level": level, "dtype": "float32"}

        txn = env.begin(write=True)
        txn.put(cls.META_KEY, json.dumps(meta).encode("utf-8"))

        n = 0
        try:
            for pid, e in _iter_residue_shards(manifest_path=Path(manifest_path), shard_root=None, filter_ids=filter_ids):
                e = torch.as_tensor(e, dtype=torch.float32)
                if e.ndim != 2 or e.shape[1] != D:
                    raise ValueError(f"Bad embedding shape for {pid}: {tuple(e.shape)} expected (*,{D})")
                arr = e.cpu().numpy().astype(np.float32, copy=False)
                txn.put(pid.encode("utf-8"), _encode_array_f32(arr))
                ids_written.append(pid)
                n += 1

                if n % write_frequency == 0:
                    txn.commit()
                    txn = env.begin(write=True)

            # store id list for fast len/iteration
            txn.put(cls.IDS_KEY, json.dumps(ids_written).encode("utf-8"))
            txn.commit()
        except Exception:
            txn.abort()
            env.close()
            raise

        env.close()
        return cls(out_path, readonly=True, lock=False)