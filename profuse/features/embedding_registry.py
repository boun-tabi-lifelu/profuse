# profuse/features/embedding_registry.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class EmbeddingSource:
    """
    Registry entry for a named embedding source.

    This is *metadata only*: it tells you where embeddings are on HF
    and what to expect dimension-wise. It does not contain any loading logic.
    """
    key: str
    hf_repo_id: str
    hf_config_name: str = "default"
    hf_split: str = "train"
    level: str = "protein"          # "protein" or "residue"
    embedding_dim: Optional[int] = None
    description: Optional[str] = None


EMBEDDING_REGISTRY: Dict[str, EmbeddingSource] = {
    "esm2_8m_cafa5_all": EmbeddingSource(
        key="esm2_8m_cafa5_all",
        hf_repo_id="your-org/profuse-embeddings-esm2-8m-cafa5-all",
        hf_config_name="default",
        hf_split="train",
        level="protein",
        embedding_dim=320,
        description=(
            "ESM-2-8M protein-level embeddings for CAFA5 proteins "
            "(train + val + test)."
        ),
    ),
    # add more entries as needed, e.g.:
    # "gnn_fused_cafa5_all": EmbeddingSource(...),
}
