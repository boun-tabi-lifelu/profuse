"""CrossAttnFusion: a GO-term decoder that cross-attends to residues.

CrossAttnFusion follows the design of PFresGO (Pan et al., Bioinformatics
39(3):btad094, 2023; https://github.com/BioColLab/PFresGO). It scores every GO
term with a Transformer decoder whose queries are the GO terms and whose
memory is the protein's residues:

1. Residue embeddings (B, L, D) are projected to the decoder width d with a
   ReLU MLP. PFresGO uses the fine-tuned encoder half of an autoencoder
   pretrained on ProtT5 embeddings (1024 -> 1024 -> 256 -> 128) and adds a
   one-hot amino-acid branch. Here the same kind of MLP sits on top of a
   profuse protein encoder and is trained end-to-end from scratch: there is
   no reconstruction pretraining and no one-hot branch.
2. Frozen GO embeddings (anc2vec in PFresGO) of shape (C, d) are the decoder
   input, shared by every protein in the batch.
3. Each decoder layer is post-LN (``PFresGO_decoder.DecoderLayer``):

       G = LN(G + Drop(SelfAttn(G, G)))     GO-GO inter-relationships
       G = LN(G + Drop(CrossAttn(G, E)))    GO queries attend to residues
       G = LN(G + Drop(FFN(G)))

4. ``GroupWiseLinear`` gives one score per term, z_c = <W_c, G_c> + b_c,
   followed by a dense C -> C layer (a Keras ``Dense`` with sigmoid in
   PFresGO). The fusion returns the pre-sigmoid logits (B, C).
"""

from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseFusion
from profuse.models.schema.outputs import EmbeddingOutput


class CrossAttnFusionAttention(nn.Module):
    """``PFresGO_decoder.MultiHeadAttention``.

    Separate d_model -> d_model query, key, value and output projections, and
    scaled dot-product attention without attention dropout.
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by num_heads={num_heads}."
            )
        self.num_heads = int(num_heads)
        self.depth = int(d_model) // self.num_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.num_heads, self.depth).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._split_heads(self.wq(query))
        k = self._split_heads(self.wk(key_value))
        v = self._split_heads(self.wv(key_value))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        b, _, n, _ = out.shape
        return self.dense(out.transpose(1, 2).reshape(b, n, self.num_heads * self.depth))


class CrossAttnFusionDecoderLayer(nn.Module):
    """``PFresGO_decoder.DecoderLayer``: GO self-attention, cross-attention, FFN."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.self_attn = CrossAttnFusionAttention(d_model, num_heads)
        self.cross_attn = CrossAttnFusionAttention(d_model, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        go: torch.Tensor,
        residues: torch.Tensor,
        residue_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # go is (1, C, d) in the first layer: the GO queries are the same for
        # every protein, so their self-attention is computed once and then
        # broadcast. Dropout is applied after the broadcast, so each protein
        # still gets its own mask, as when PFresGO tiles the label embeddings.
        attn = self.self_attn(go, go)
        batch = residues.shape[0]
        if go.shape[0] != batch:
            go = go.expand(batch, -1, -1)
            attn = attn.expand(batch, -1, -1)
        go = self.norm1(go + self.dropout1(attn))
        go = self.norm2(go + self.dropout2(self.cross_attn(go, residues, residue_mask)))
        return self.norm3(go + self.dropout3(self.ffn(go)))


class GroupWiseLinear(nn.Module):
    """``PFresGO_util.GroupWiseLinear`` without its final dense layer.

    Scores term c as <W_c, x_c> + b_c, with W and b drawn from N(0, init_std).
    """

    def __init__(self, num_terms: int, d_model: int, bias: bool = True, init_std: float = 0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_terms, d_model))
        self.bias = nn.Parameter(torch.empty(num_terms)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=init_std)
        if self.bias is not None:
            nn.init.normal_(self.bias, mean=0.0, std=init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum("bcd,cd->bc", x, self.weight)
        if self.bias is not None:
            scores = scores + self.bias
        return scores


class CrossAttnFusion(BaseFusion):
    """GO-term decoder over residue embeddings (B, L, D) and GO embeddings (C, Dg), after PFresGO.

    Parameters
    ----------
    num_terms : int
        Size of the label space C. The output layers have one weight vector
        per term, so the GO embeddings must arrive in label-map order.
    protein_dim, label_dim : int
        Residue and GO embedding widths. ``ProteinGOFusion`` fills them from
        the encoders' ``output_dim``.
    d_model : int or None
        Decoder width. ``None`` uses ``label_dim``, so the frozen GO
        embeddings enter the decoder unprojected, as in PFresGO (128-d
        anc2vec with d_model 128). Any other value adds a linear projection
        of the GO embeddings.
    num_layers : int
        Decoder layers. PFresGO uses 2 for MF and CC and 1 for BP.
    num_heads, ff_dim, dropout : int, int, float
        Attention heads, FFN width and the decoder's sublayer dropout.
        PFresGO uses 8, 1024 and 0.1.
    residue_hidden_dims : sequence of int
        Hidden widths of the ReLU MLP that projects residues to ``d_model``.
        The default matches the layer widths of PFresGO's autoencoder
        encoder (1024 -> 256 -> d_model); ``[]`` gives a single linear + ReLU
        layer.
    residue_dropout : float
        Dropout on the projected residues (PFresGO's ``--dropout``, 0.3).
    residue_input_norm : bool
        Apply a LayerNorm to the residue embeddings before the residue MLP,
        as SPROF-GO does. PFresGO has none: its residues come out of a
        pretrained autoencoder. Raw ESM-1b has a few outlier dimensions
        (per-dim SD up to ~8x the median), which the from-scratch MLP
        otherwise sees unscaled.
    label_mixing : bool
        Apply PFresGO's dense C -> C layer after ``GroupWiseLinear``. It has
        C^2 weights (122M on BPO with 11,070 terms).
    output_init_std : float
        Std of the normal init of the ``GroupWiseLinear`` weights and biases.
    """

    consumes_residue_embeddings = True

    def __init__(
        self,
        num_terms: int,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        d_model: Optional[int] = None,
        num_layers: int = 2,
        num_heads: int = 8,
        ff_dim: int = 1024,
        dropout: float = 0.1,
        residue_hidden_dims: Sequence[int] = (1024, 256),
        residue_dropout: float = 0.3,
        residue_input_norm: bool = False,
        label_mixing: bool = True,
        output_init_std: float = 0.2,
    ):
        super().__init__()
        if num_terms is None or int(num_terms) <= 0:
            raise ValueError("CrossAttnFusion requires num_terms > 0 (e.g. ${dataset.num_classes}).")
        if protein_dim is None or label_dim is None:
            raise ValueError(
                "CrossAttnFusion requires protein_dim and label_dim. Set "
                "protein_encoder.output_dim and go_encoder.output_dim, or pass them "
                "in the fusion config."
            )
        if int(num_layers) <= 0:
            raise ValueError("num_layers must be > 0.")

        self.num_terms = int(num_terms)
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)
        self.d_model = int(d_model) if d_model is not None else self.label_dim
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.ff_dim = int(ff_dim)
        self.dropout = float(dropout)
        self.residue_hidden_dims: List[int] = [int(d) for d in residue_hidden_dims]
        self.residue_dropout = float(residue_dropout)
        self.residue_input_norm = bool(residue_input_norm)
        self.label_mixing = bool(label_mixing)
        self.output_init_std = float(output_init_std)
        self.output_dim = self.num_terms

        residue_layers: List[nn.Module] = []
        if self.residue_input_norm:
            residue_layers.append(nn.LayerNorm(self.protein_dim))
        in_dim = self.protein_dim
        for out_dim in [*self.residue_hidden_dims, self.d_model]:
            residue_layers += [nn.Linear(in_dim, out_dim), nn.ReLU()]
            in_dim = out_dim
        self.residue_projection = nn.Sequential(*residue_layers)
        self.residue_projection_dropout = nn.Dropout(self.residue_dropout)

        self.go_projection = (
            nn.Identity()
            if self.d_model == self.label_dim
            else nn.Linear(self.label_dim, self.d_model)
        )

        self.layers = nn.ModuleList(
            CrossAttnFusionDecoderLayer(self.d_model, self.num_heads, self.ff_dim, self.dropout)
            for _ in range(self.num_layers)
        )

        # Keras Dense layers start from Glorot-uniform weights and zero biases.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        # Created after the loop so these keep their own init.
        self.group_linear = GroupWiseLinear(
            self.num_terms, self.d_model, bias=True, init_std=self.output_init_std
        )
        self.term_mixing: Optional[nn.Linear] = None
        if self.label_mixing:
            self.term_mixing = nn.Linear(self.num_terms, self.num_terms)
            nn.init.xavier_uniform_(self.term_mixing.weight)
            nn.init.zeros_(self.term_mixing.bias)

    def _residue_attention_mask(
        self,
        embeddings: EmbeddingOutput,
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """(B, 1, 1, L) boolean mask, True for real residues; None if lengths are unknown.

        A protein without residues (absent from the residue store) attends over
        all of its padded positions. That is what PFresGO's additive mask does:
        adding -1e9 to every logit of a row leaves its softmax unchanged.
        """
        residue_indices = getattr(embeddings, "residue_indices", None)
        if residue_indices is None:
            return None
        lengths = torch.tensor(
            [len(indices) if indices is not None else seq_len for indices in residue_indices],
            device=device,
            dtype=torch.long,
        )
        valid = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        valid |= (lengths == 0).unsqueeze(1)
        return valid[:, None, None, :]

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("CrossAttnFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings
        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        if x.dim() != 3 or x.shape[-1] != self.protein_dim:
            raise ValueError(
                f"Expected residue embeddings (B, L, {self.protein_dim}), got {tuple(x.shape)}."
            )
        if y.dim() != 2 or y.shape != (self.num_terms, self.label_dim):
            raise ValueError(
                f"Expected GO embeddings ({self.num_terms}, {self.label_dim}), "
                f"got {tuple(y.shape)}."
            )

        ref = self.group_linear.weight
        x = x.to(device=ref.device, dtype=ref.dtype)
        y = y.to(device=ref.device, dtype=ref.dtype)

        residue_mask = self._residue_attention_mask(embeddings, x.shape[1], x.device)
        residues = self.residue_projection_dropout(self.residue_projection(x))

        go = self.go_projection(y).unsqueeze(0)
        for layer in self.layers:
            go = layer(go, residues, residue_mask)

        scores = self.group_linear(go)
        if self.term_mixing is not None:
            scores = self.term_mixing(scores)

        srcs = []
        for source in (embeddings.sources, label_embeddings.sources):
            if source:
                srcs.extend(source if isinstance(source, list) else [source])
        return EmbeddingOutput(
            embeddings=scores,
            sources="cross_attn_fusion(" + ",".join(srcs) + ")" if srcs else "cross_attn_fusion",
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.cross_attn_fusion.CrossAttnFusion",
            "num_terms": self.num_terms,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout,
            "residue_hidden_dims": list(self.residue_hidden_dims),
            "residue_dropout": self.residue_dropout,
            "residue_input_norm": self.residue_input_norm,
            "label_mixing": self.label_mixing,
            "output_init_std": self.output_init_std,
        }
