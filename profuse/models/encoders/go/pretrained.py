import json
from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch
import torch.nn as nn
from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput

class PretrainedGOEncoder(BaseGOEncoder):
    """
    A GO encoder that uses a pretrained embedding matrix.
    Useful when you have precomputed embeddings for all GO terms (e.g., from Node2Vec).
    """

    def __init__(
        self,
        embeddings: Optional[Union[str, Path, torch.Tensor]] = None,
        freeze: bool = True,
        term2id: Optional[Union[str, Path, Dict[str, int]]] = None,
        parquet_path: Optional[Union[str, Path]] = None,
        local_dir: Optional[Union[str, Path]] = None,
        id_column: str = "go_id",
        embedding_column: str = "embedding",
        feature_key: str = "indices",
        unknown_index: Optional[int] = None,
        embedding_dim: Optional[int] = None,
        **kwargs,
    ):
        """
        Args:
            embeddings: Tensor of shape (num_embeddings, embedding_dim), or a path
                to a torch-saved tensor. Optional when parquet_path/local_dir is set.
            freeze: Whether to freeze the embeddings
            term2id: Optional GO term -> row index map, or path to a JSON map. When
                provided, the encoder looks up GO IDs directly from go_input.go_terms.
                Otherwise it reads integer indices from go_input.features[feature_key]
                or falls back to casting go_terms to integers.
            parquet_path: Optional path to embeddings.parquet with go_id/embedding rows.
            local_dir: Optional archive directory containing embeddings.parquet.
            id_column: Parquet/archive column containing GO IDs.
            embedding_column: Parquet/archive column containing dense vectors.
            feature_key: Feature key used when term2id is not provided.
            unknown_index: Optional index for terms missing from term2id. If unset,
                missing terms raise KeyError.
        """
        super().__init__(**kwargs)
        if isinstance(term2id, (str, Path)):
            with Path(term2id).open("r", encoding="utf-8") as handle:
                term2id = json.load(handle)
        self.term2id = {str(k): int(v) for k, v in term2id.items()} if term2id else None
        self.feature_key = feature_key
        self.unknown_index = unknown_index

        if embeddings is None and (parquet_path is not None or local_dir is not None):
            embeddings = self._load_matrix_from_parquet_archive(
                parquet_path=parquet_path,
                local_dir=local_dir,
                id_column=id_column,
                embedding_column=embedding_column,
            )
        elif isinstance(embeddings, (str, Path)):
            embeddings = torch.load(Path(embeddings), map_location="cpu")

        if embeddings is None:
            raise ValueError(
                "PretrainedGOEncoder requires either embeddings or parquet_path/local_dir."
            )

        embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        if embeddings.ndim != 2:
            raise ValueError(
                f"PretrainedGOEncoder expects a 2D embedding matrix, got {tuple(embeddings.shape)}"
            )
        if embedding_dim is not None and int(embedding_dim) != int(embeddings.shape[1]):
            raise ValueError(
                f"Configured embedding_dim={embedding_dim}, but loaded matrix has "
                f"dimension {embeddings.shape[1]}."
            )

        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze)
        self.num_embeddings = embeddings.shape[0]
        self.embedding_dim = embeddings.shape[1]
        self.output_dim = self.embedding_dim

    def _load_matrix_from_parquet_archive(
        self,
        *,
        parquet_path: Optional[Union[str, Path]],
        local_dir: Optional[Union[str, Path]],
        id_column: str,
        embedding_column: str,
    ) -> torch.Tensor:
        if self.term2id is None:
            raise ValueError("Loading GO embeddings from parquet requires term2id.")

        if parquet_path is not None:
            parquet_path = Path(parquet_path)
            local_dir = parquet_path.parent
        if local_dir is None:
            raise ValueError("Set parquet_path or local_dir for parquet GO embeddings.")

        from profuse.features.precomputed_store import BaseEmbeddingStore

        ids, embs = BaseEmbeddingStore.collect_dense_embeddings(
            local_dir=Path(local_dir),
            id_column=id_column,
            embedding_column=embedding_column,
        )
        id_to_emb = {
            str(go_id): torch.as_tensor(emb, dtype=torch.float32)
            for go_id, emb in zip(ids, embs)
        }
        missing = [go_id for go_id in self.term2id if go_id not in id_to_emb]
        if missing:
            preview = ", ".join(missing[:10])
            raise KeyError(
                f"Parquet GO embedding archive is missing {len(missing)} terms from "
                f"term2id. First missing terms: {preview}"
            )

        ordered = [None] * len(self.term2id)
        for go_id, idx in self.term2id.items():
            if idx < 0 or idx >= len(ordered):
                raise ValueError(
                    f"term2id index for {go_id} is out of range: {idx} "
                    f"for vocab size {len(ordered)}."
                )
            ordered[idx] = id_to_emb[go_id]
        empty_rows = [idx for idx, emb in enumerate(ordered) if emb is None]
        if empty_rows:
            raise ValueError(
                "term2id does not define a contiguous row mapping. "
                f"First missing row indices: {empty_rows[:10]}"
            )
        return torch.stack(ordered, dim=0)

    @staticmethod
    def _indices_from_integer_terms(go_terms, device: torch.device) -> torch.Tensor:
        batch_size = len(go_terms)
        max_len = max((len(terms) for terms in go_terms), default=0)
        if max_len == 0:
            return torch.empty((batch_size, 0), dtype=torch.long, device=device)

        padded_indices = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for i, terms in enumerate(go_terms):
            indices = [int(term) for term in terms]
            if indices:
                padded_indices[i, : len(indices)] = torch.tensor(
                    indices,
                    dtype=torch.long,
                    device=device,
                )
        return padded_indices

    def _indices_from_terms(self, go_terms, device: torch.device) -> torch.Tensor:
        if self.term2id is None:
            raise ValueError("_indices_from_terms requires term2id.")

        batch_size = len(go_terms)
        max_len = max((len(terms) for terms in go_terms), default=0)
        if max_len == 0:
            return torch.empty((batch_size, 0), dtype=torch.long, device=device)

        padded_indices = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for i, terms in enumerate(go_terms):
            indices = []
            for term in terms:
                term = str(term)
                idx = self.term2id.get(term)
                if idx is None:
                    if self.unknown_index is None:
                        raise KeyError(f"GO term '{term}' not found in pretrained term2id map.")
                    idx = self.unknown_index
                indices.append(int(idx))
            if indices:
                padded_indices[i, : len(indices)] = torch.tensor(
                    indices,
                    dtype=torch.long,
                    device=device,
                )
        return padded_indices

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        device = self.embedding.weight.device
        if self.term2id is not None:
            indices = self._indices_from_terms(go_input.go_terms, device)
        elif go_input.features is not None and self.feature_key in go_input.features:
            indices = go_input.features[self.feature_key].to(device)
        else:
            indices = self._indices_from_integer_terms(go_input.go_terms, device)

        embeddings = self.embedding(indices) # (B, L, D) or (C, D)

        return BatchGOEmbeddingOutput(
            embeddings=embeddings,
            sources=["pretrained_go_embedding"]
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        # Not saving the huge embedding tensor in config, maybe just shape
        config.update({
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "feature_key": self.feature_key,
            "freeze": not self.embedding.weight.requires_grad,
            "has_term2id": self.term2id is not None,
            "unknown_index": self.unknown_index,
        })
        return config
