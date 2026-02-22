import torch
import torch.nn as nn
from profuse.models.schema.inputs import BatchProteinInput


class InjectNodeFeatures(nn.Module):
    """
    Task transform: gather residue embeddings from features[source_key] into
    PyG Batch .x on features[graph_key] using an explicit node→sequence index.

    Requires ``pyg.residue_idx`` (LongTensor[num_nodes]) on the PyG Batch: for
    each graph node, its 0-based position in the embedding sequence used for the
    source modality.  This eliminates all truncation/padding heuristics and makes
    the correspondence exact even when PDB structures have missing residues.

    With Option B (resolved-only sequences), ``residue_idx = arange(num_nodes)``
    and is set automatically by ``protein_to_pyg``.  With Option A (full-polymer
    sequences including 'X' for unresolved positions) the same gather logic works
    unchanged — only the values of ``residue_idx`` differ.

    Sequence lengths per sample are read from
    ``batch.features["{source_key}__lengths"]`` (set by
    ``PrecomputedEmbeddingFeaturizer``) and used for an optional bounds check.
    """

    def __init__(
        self,
        source_key: str = "esm",
        graph_key: str = "struct",
        *,
        require_residue_idx: bool = True,
    ) -> None:
        super().__init__()
        self.source_key = source_key
        self.graph_key = graph_key
        self.require_residue_idx = require_residue_idx

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.features is None:
            return batch
        if self.source_key not in batch.features:
            return batch
        if self.graph_key not in batch.features:
            return batch

        source = batch.features[self.source_key]  # [B, Lmax, D]
        pyg = batch.features[self.graph_key]       # PyG Batch

        if self.require_residue_idx and not hasattr(pyg, "residue_idx"):
            raise ValueError(
                f"InjectNodeFeatures: pyg.residue_idx is required for residue alignment "
                f"but was not found on the PyG Batch (graph_key='{self.graph_key}'). "
                f"Ensure graphs are built with protein_to_pyg (which sets residue_idx), "
                f"or pass require_residue_idx=False to disable this check."
            )

        if not hasattr(pyg, "batch") or pyg.batch is None:
            raise ValueError(
                f"InjectNodeFeatures: PyG Batch (graph_key='{self.graph_key}') must "
                f"have a pyg.batch attribute. Got None."
            )

        B = source.size(0)
        n_graphs = int(pyg.batch.max().item()) + 1
        if n_graphs != B:
            raise ValueError(
                f"InjectNodeFeatures: batch size mismatch: source has B={B} but "
                f"PyG batch has {n_graphs} graphs."
            )

        g = pyg.batch.long()         # [N] — node → graph index
        r = pyg.residue_idx.long()   # [N] — node → sequence position

        # Optional bounds check using per-key lengths stored by PrecomputedEmbeddingFeaturizer.
        lengths_key = f"{self.source_key}__lengths"
        lengths = (
            batch.features.get(lengths_key)
            if isinstance(batch.features, dict)
            else None
        )
        if lengths is not None:
            lengths = lengths.long()
            oob = (r < 0) | (r >= lengths[g])
            if oob.any():
                bad = oob.nonzero(as_tuple=False).squeeze(-1)
                raise ValueError(
                    f"InjectNodeFeatures: residue_idx out of bounds for "
                    f"{oob.sum().item()} node(s). "
                    f"First bad node: idx={bad[0].item()}, "
                    f"residue_idx={r[bad[0]].item()}, "
                    f"sequence length={lengths[g[bad[0]]].item()}."
                )

        # Gather: each node gets the embedding at its sequence position.
        pyg.x = source[g, r, :]  # [N, D]
        batch.features[self.graph_key] = pyg
        return batch
