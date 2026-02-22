import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
import logging
import numpy as np
import torch

from profuse.features.precomputed_store import BaseEmbeddingStore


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
    ) -> None:
        self.data_path = Path(data_path)
        self.index = index
        self.embedding_dim = int(embedding_dim)
        self.total_residues = int(total_residues)
        self.dtype = np.dtype(dtype)

        super().__init__(embedding_dim=self.embedding_dim)

        # lazy memmap
        self._memmap: Optional[np.memmap] = None

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    @property
    def memmap(self) -> np.memmap:
        if self._memmap is None:
            if not self.data_path.exists():
                if self.manifest_path is None:
                    raise FileNotFoundError(
                        f"Memmap file and manifest not found: {self.data_path}\n"
                        "Cannot build ResidueMemmapStore without source data."
                    )
                else:
                    logger.warning(
                        f"Memmap file not found: {self.data_path}\n"
                        "Attempting to build from shards as fallback..."
                    )
                    ResidueMemmapStore.build_from_shards(
                        manifest_path=self.manifest_path,
                        out_dir=self.data_path.parent,
                        base_name=self.data_path.stem,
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
        arr = self.memmap[offset : offset + length]  # (L_i, D)
        # Copy to decouple from the underlying memmap, which is read-only
        return torch.from_numpy(arr.copy())

    def get_batch(self, ids: Sequence[str]) -> List[torch.Tensor]:
        return [self.get(pid) for pid in ids]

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
