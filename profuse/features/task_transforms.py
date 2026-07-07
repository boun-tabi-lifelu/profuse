import torch
import torch.nn as nn
from profuse.models.schema.inputs import BatchProteinInput


class InjectNodeFeatures(nn.Module):
    def __init__(
        self,
        source_key: str = "esm",
        graph_key: str = "struct",
        *,
        require_residue_idx: bool = True,
        strict: bool = False,   
        fill_value: float = 0.0 
    ) -> None:
        """
        Injects per-residue features from batch.features[source_key] into pyg.x of the graph in batch.features[graph_key].
        """
        super().__init__()
        self.source_key = source_key
        self.graph_key = graph_key
        self.require_residue_idx = require_residue_idx
        self.strict = strict
        self.fill_value = float(fill_value)

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.features is None:
            return batch
        if self.source_key not in batch.features:
            return batch
        if self.graph_key not in batch.features:
            return batch

        source = batch.features[self.source_key]   # [B, Lmax, D]
        pyg = batch.features[self.graph_key]       # PyG Batch

        if self.require_residue_idx and not hasattr(pyg, "residue_idx"):
            raise ValueError(
                f"InjectNodeFeatures: pyg.residue_idx is required but missing "
                f"(graph_key='{self.graph_key}')."
            )
        if not hasattr(pyg, "batch") or pyg.batch is None:
            raise ValueError("InjectNodeFeatures: PyG Batch must have pyg.batch.")

        B, Lmax, D = source.shape
        n_graphs = int(pyg.batch.max().item()) + 1
        if n_graphs != B:
            raise ValueError(
                f"InjectNodeFeatures: batch size mismatch: source B={B}, pyg graphs={n_graphs}"
            )

        g = pyg.batch.long()        # [N]
        r = pyg.residue_idx.long()  # [N] can include -1

        # Get per-protein true lengths if available, else fall back to Lmax
        lengths_key = f"{self.source_key}__lengths"
        lengths = None
        if isinstance(batch.features, dict) and lengths_key in batch.features:
            lengths = batch.features[lengths_key].long()  # [B]
        else:
            lengths = torch.full((B,), Lmax, device=g.device, dtype=torch.long)

        # Positive out-of-range residue indices (e.g. ESM1b truncation at 1022):
        # in strict mode raise; otherwise treat like -1 nodes and fill with fill_value.
        oob = r >= lengths[g]
        if oob.any() and self.strict:
            bad = oob.nonzero(as_tuple=False).squeeze(-1)
            i0 = int(bad[0].item())
            raise ValueError(
                f"InjectNodeFeatures: residue_idx out of bounds for {bad.numel()} node(s). "
                f"First bad node idx={i0}, residue_idx={int(r[i0])}, "
                f"seq_len={int(lengths[int(g[i0])])}."
            )

        # Valid node mask: r in [0, lengths[g)-1]
        valid = (r >= 0) & (r < lengths[g])

        if self.strict and (~valid).any():
            bad = (~valid).nonzero(as_tuple=False).squeeze(-1)
            i0 = int(bad[0].item())
            raise ValueError(
                f"InjectNodeFeatures: invalid residue_idx for {bad.numel()} node(s). "
                f"First bad node idx={i0}, residue_idx={int(r[i0])}, "
                f"seq_len={int(lengths[int(g[i0])])}."
            )

        # Allocate x and fill only valid nodes
        x = torch.full((pyg.num_nodes, D), self.fill_value, device=source.device, dtype=source.dtype)
        if valid.any():
            gv = g[valid]
            rv = r[valid]
            x[valid] = source[gv, rv, :]

        pyg.x = x
        pyg.residue_mask = valid  # handy for debugging / later pooling
        batch.features[self.graph_key] = pyg
        return batch
