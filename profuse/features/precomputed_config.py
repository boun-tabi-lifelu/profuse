# profuse/features/precomputed_config.py

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional, Sequence

from .embedding_archive import EmbeddingArchive, EmbeddingArchiveSpec
from .precomputed_store import (
    BaseEmbeddingStore,
    InMemoryEmbeddingStore,
    MemmapEmbeddingStore,
)
from .residue_store import (
    ResidueShardStore,
    ResidueMemmapStore,
    ResidueTensorStore,
    ResidueHDF5Store,
    ResidueLMDBStore,
    ResiduePTFileStore,
)


@dataclass
class PrecomputedEmbeddingConfig:
    """
    Configuration for a single precomputed embedding source.

    Responsible solely for:
      - validating config,
      - constructing the appropriate BaseEmbeddingStore.

    It does *not* know about batch structure or models.
    """

    feature_key: str = ""  # must be set explicitly; no implicit default
    level: Literal["protein", "residue"] = "protein"
    backend: Literal["memmap", "in_memory", "shard", "hdf5", "lmdb", "pt_files"] = "memmap"

    # Where caches live (memmap/hdf5/lmdb)
    cache_dir: Optional[str] = None
    base_name: str = "embeddings"

    build_if_missing: bool = True
    overwrite: bool = False

    # HF dataset source (protein-level)
    hf_repo_id: Optional[str] = None
    hf_config_name: Optional[str] = None
    hf_split: str = "train"
    hf_cache_dir: Optional[str] = None

    # Local directory (protein-level archive)
    local_dir: Optional[str] = None

    # Optional subset of IDs
    filter_ids: List[str] = field(default_factory=list)

    # Residue shards manifest + caching
    manifest_path: Optional[str] = None
    max_cached_shards: int = 2

    # (Optional) HDF5 knobs
    hdf5_compression: Optional[str] = "lzf"
    hdf5_chunk_rows: int = 8192

    # (Optional) LMDB knobs
    lmdb_map_size_gb: float = 64.0

    # (Optional) memmap RAM loading knobs
    load_into_ram: bool = False
    ram_dtype: Literal["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"] = "float32"
    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def build_store(self) -> BaseEmbeddingStore:
        if not self.feature_key:
            raise ValueError(
                "PrecomputedEmbeddingConfig.feature_key must be set explicitly "
                "(e.g. 'esm2_8m_hf', 'esm1b_hf').  "
                "Check your precomputed_cfg in the features / model config."
            )
        if self.level == "protein":
            return self._build_protein_store()
        if self.level == "residue":
            return self._build_residue_store()
        raise ValueError(f"Unknown level: {self.level}")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _make_protein_archive(self) -> EmbeddingArchive:
        local_dir_path: Optional[Path] = (
            Path(self.local_dir) if self.local_dir is not None else None
        )

        if self.hf_repo_id is not None and local_dir_path is not None:
            raise ValueError(
                "PrecomputedEmbeddingConfig: both hf_repo_id and local_dir are set "
                "for a protein-level source; choose exactly one."
            )

        if self.hf_repo_id is None and local_dir_path is None:
            raise ValueError(
                "PrecomputedEmbeddingConfig: for level='protein', you must provide "
                "either hf_repo_id or local_dir."
            )

        spec = EmbeddingArchiveSpec(
            local_dir=local_dir_path,
            hf_repo_id=self.hf_repo_id,
            hf_config_name=self.hf_config_name,
            hf_split=self.hf_split,
            hf_cache_dir=self.hf_cache_dir,
        )
        return EmbeddingArchive(spec)

    def _build_protein_store(self) -> BaseEmbeddingStore:
        archive = self._make_protein_archive()
        filter_ids: Optional[Sequence[str]] = self.filter_ids or None

        if self.backend == "in_memory":
            return InMemoryEmbeddingStore.from_archive(
                archive=archive,
                filter_ids=filter_ids,
            )

        if self.backend == "memmap":
            if self.cache_dir is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: cache_dir must be set for "
                    "backend='memmap' (protein)."
                )
            cache_dir = Path(self.cache_dir)

            try:
                return MemmapEmbeddingStore.load_existing(
                    out_dir=cache_dir,
                    base_name=self.base_name,
                )
            except FileNotFoundError:
                if not self.build_if_missing:
                    raise

            return MemmapEmbeddingStore.build_from_archive(
                archive=archive,
                out_dir=cache_dir,
                base_name=self.base_name,
                filter_ids=filter_ids,
                overwrite=self.overwrite,
            )

        if self.backend == "shard":
            raise NotImplementedError(
                "backend='shard' + level='protein' is not supported. "
                "Use 'memmap' or 'in_memory' for protein-level embeddings."
            )

        raise ValueError(f"Unknown backend for protein level: {self.backend}")

    
    def _build_residue_store(self) -> BaseEmbeddingStore:
        filter_ids: Optional[Sequence[str]] = self.filter_ids or None
        backend = (self.backend or "").lower()

        # --------------------------- shard --------------------------- #
        if backend == "shard":
            if self.manifest_path is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: manifest_path must be set for "
                    "backend='shard' and level='residue'."
                )
            return ResidueShardStore(
                manifest_path=Path(self.manifest_path),
                max_cached_shards=self.max_cached_shards,
            )
        
        # --------------------------- memmap -------------------------- #
        if backend == "memmap":
            if self.cache_dir is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: cache_dir must be set for "
                    "backend='memmap' and level='residue'."
                )
            cache_dir = Path(self.cache_dir)
            

            try:
                if self.load_into_ram:
                    return ResidueTensorStore.load_from_memmap(
                        out_dir=cache_dir,
                        base_name=self.base_name,
                        ram_dtype=self.ram_dtype,
                    )
                return ResidueMemmapStore.load_existing(
                    out_dir=cache_dir,
                    base_name=self.base_name,
                )
            except FileNotFoundError:
                if not self.build_if_missing:
                    raise

            if self.manifest_path is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: manifest_path must be set to build "
                    "residue memmap from shards."
                )

            return ResidueMemmapStore.build_from_shards(
                manifest_path=Path(self.manifest_path),
                out_dir=cache_dir,
                base_name=self.base_name,
                filter_ids=filter_ids,
                overwrite=self.overwrite,
            )

          # --------------------------- hdf5 ---------------------------- #
        if backend == "hdf5":
            if self.cache_dir is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: cache_dir must be set for "
                    "backend='hdf5' and level='residue'."
                )
            cache_dir = Path(self.cache_dir)
            out_path = cache_dir / f"{self.base_name}.h5"
            if out_path.exists():
                return ResidueHDF5Store(out_path)

            if not self.build_if_missing:
                raise FileNotFoundError(
                    f"Residue HDF5 store not found: {out_path} (build_if_missing=False)"
                )

            if self.manifest_path is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: manifest_path must be set to build "
                    "residue HDF5 from shards."
                )

            return ResidueHDF5Store.build_from_shards(
                manifest_path=Path(self.manifest_path),
                out_path=out_path,
                filter_ids=filter_ids,
                overwrite=self.overwrite,
                compression=getattr(self, "hdf5_compression", "lzf"),
                chunk_rows=int(getattr(self, "hdf5_chunk_rows", 8192)),
            )

        # --------------------------- lmdb ---------------------------- #
        if backend == "lmdb":
            if self.cache_dir is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: cache_dir must be set for "
                    "backend='lmdb' and level='residue'."
                )
            cache_dir = Path(self.cache_dir)
            out_path = cache_dir / f"{self.base_name}.lmdb"
            if out_path.exists():
                return ResidueLMDBStore(out_path, readonly=True, lock=False)

            if not self.build_if_missing:
                raise FileNotFoundError(
                    f"Residue LMDB store not found: {out_path} (build_if_missing=False)"
                )

            if self.manifest_path is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: manifest_path must be set to build "
                    "residue LMDB from shards."
                )

            return ResidueLMDBStore.build_from_shards(
                manifest_path=Path(self.manifest_path),
                out_path=out_path,
                filter_ids=filter_ids,
                overwrite=self.overwrite,
                map_size_gb=float(getattr(self, "lmdb_map_size_gb", 64.0)),
            )

        if backend == "pt_files":
            if self.cache_dir is None:
                raise ValueError(
                    "PrecomputedEmbeddingConfig: cache_dir must be set for "
                    "backend='pt_files' and level='residue'."
                )
            return ResiduePTFileStore.load_existing(
                out_dir=Path(self.cache_dir),
                base_name=self.base_name,
            )



        # ------------------------- in_memory ------------------------- #
        if backend == "in_memory":
            raise NotImplementedError(
                "backend='in_memory' + level='residue' is not supported. "
                "Residue embeddings are ragged; use 'shard', 'memmap', 'hdf5', or 'lmdb'."
            )

        raise ValueError(f"Unknown backend for residue level: {self.backend!r}")
