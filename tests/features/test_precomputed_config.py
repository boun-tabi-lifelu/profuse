import pytest

from profuse.features.precomputed_config import PrecomputedEmbeddingConfig


def test_residue_memmap_requires_cache_dir_before_path_resolution():
    cfg = PrecomputedEmbeddingConfig(
        feature_key="esm",
        level="residue",
        backend="memmap",
        manifest_path="data/embeddings/example/manifest.json",
        cache_dir=None,
    )

    with pytest.raises(ValueError, match="cache_dir must be set"):
        cfg.build_store()
