from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseFusion, BaseFusionConfig
from profuse.models.schema.outputs import EmbeddingOutput


@dataclass
class GOResidueAttentionFusionConfig(BaseFusionConfig):
    latent_dim: int = 512
    dropout: float = 0.1
    pre_norm: Optional[str] = "ln"
    learn_term_bias: bool = True
    term_bias_init: float = 0.0
    term_bias_num_terms: Optional[int] = None
    protein_dim: Optional[int] = None
    label_dim: Optional[int] = None
    debug: bool = False
    debug_prefix: str = "[GOResidueAttentionFusion]"

    def to_kwargs(self) -> Dict[str, Any]:
        return self.__dict__.copy()


# class _TransformerTermDecoderLayer(nn.Module):
#     def __init__(
#         self,
#         latent_dim: int,
#         num_heads: int,
#         ff_dim: int,
#         dropout: float,
#         activation: str,
#     ):
#         super().__init__()
#         self.self_attn = nn.MultiheadAttention(
#             embed_dim=latent_dim,
#             num_heads=num_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.cross_attn = nn.MultiheadAttention(
#             embed_dim=latent_dim,
#             num_heads=num_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.self_norm = nn.LayerNorm(latent_dim)
#         self.cross_norm = nn.LayerNorm(latent_dim)
#         self.ff_norm = nn.LayerNorm(latent_dim)
#         if activation == "gelu":
#             act = nn.GELU()
#         elif activation == "relu":
#             act = nn.ReLU()
#         else:
#             raise ValueError(f"Unsupported decoder activation: {activation}")
#         self.ff = nn.Sequential(
#             nn.Linear(latent_dim, ff_dim),
#             act,
#             nn.Dropout(dropout),
#             nn.Linear(ff_dim, latent_dim),
#         )
#         self.dropout = nn.Dropout(dropout)

#     def forward(
#         self,
#         term_states: torch.Tensor,
#         protein_tokens: torch.Tensor,
#         *,
#         self_attn_mask: Optional[torch.Tensor] = None,
#         protein_key_padding_mask: Optional[torch.Tensor] = None,
#         need_weights: bool = False,
#     ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
#         self_out, self_weights = self.self_attn(
#             query=term_states,
#             key=term_states,
#             value=term_states,
#             attn_mask=self_attn_mask,
#             need_weights=need_weights,
#             average_attn_weights=False,
#         )
#         term_states = self.self_norm(term_states + self.dropout(self_out))

#         cross_out, cross_weights = self.cross_attn(
#             query=term_states,
#             key=protein_tokens,
#             value=protein_tokens,
#             key_padding_mask=protein_key_padding_mask,
#             need_weights=need_weights,
#             average_attn_weights=False,
#         )
#         term_states = self.cross_norm(term_states + self.dropout(cross_out))

#         ff_out = self.ff(term_states)
#         term_states = self.ff_norm(term_states + self.dropout(ff_out))
#         return term_states, self_weights, cross_weights

class _TransformerTermDecoderLayer(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        residual_scale: float = 0.5,
        norm_eps: float = 1e-5,
    ):
        super().__init__()

        self.residual_scale = residual_scale

        self.self_norm = nn.LayerNorm(latent_dim, eps=norm_eps)
        self.cross_norm = nn.LayerNorm(latent_dim, eps=norm_eps)
        self.ff_norm = nn.LayerNorm(latent_dim, eps=norm_eps)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        if activation == "gelu":
            act = nn.GELU()
        elif activation == "relu":
            act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        self.ff = nn.Sequential(
            nn.Linear(latent_dim, ff_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(ff_dim, latent_dim),
        )

        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        # gentler init helps early Transformer stability
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        term_states: torch.Tensor,
        protein_tokens: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
        protein_key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ):
        # 1) GO self-attention: PreNorm
        q = self.self_norm(term_states)

        self_out, self_weights = self.self_attn(
            q,
            q,
            q,
            attn_mask=self_attn_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )

        self_out = torch.nan_to_num(self_out, nan=0.0, posinf=1e4, neginf=-1e4)
        term_states = term_states + self.residual_scale * self.dropout(self_out)

        # 2) protein cross-attention: PreNorm on query
        q = self.cross_norm(term_states)

        cross_out, cross_weights = self.cross_attn(
            q,
            protein_tokens,
            protein_tokens,
            key_padding_mask=protein_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )

        cross_out = torch.nan_to_num(cross_out, nan=0.0, posinf=1e4, neginf=-1e4)
        term_states = term_states + self.residual_scale * self.dropout(cross_out)

        # 3) FFN: PreNorm
        ff_in = self.ff_norm(term_states)
        ff_out = self.ff(ff_in)
        ff_out = torch.nan_to_num(ff_out, nan=0.0, posinf=1e4, neginf=-1e4)

        term_states = term_states + self.residual_scale * self.dropout(ff_out)

        return term_states, self_weights, cross_weights
class GOResidueAttentionFusion(BaseFusion):
    consumes_residue_embeddings = True

    def __init__(
        self,
        latent_dim: int = 512,
        dropout: float = 0.1,
        pre_norm: Optional[str] = "ln",
        learn_term_bias: bool = True,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        debug: bool = False,
        debug_prefix: str = "[GOResidueAttentionFusion]",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.latent_dim = int(latent_dim)
        self.dropout = float(dropout)
        self.pre_norm = pre_norm
        self.learn_term_bias = bool(learn_term_bias)
        self.term_bias_init = float(term_bias_init)
        self.term_bias_num_terms = (
            int(term_bias_num_terms) if term_bias_num_terms is not None else None
        )
        self.debug = bool(debug)
        self.debug_prefix = debug_prefix

        if self.learn_term_bias and self.term_bias_num_terms is None:
            raise ValueError(
                "learn_term_bias=True requires term_bias_num_terms before optimizer creation."
            )

        self.term_bias = (
            nn.Parameter(torch.full((self.term_bias_num_terms,), self.term_bias_init))
            if self.learn_term_bias
            else None
        )

        self._built = False
        self.protein_dim: Optional[int] = None
        self.label_dim: Optional[int] = None

        self.protein_norm: Optional[nn.Module] = None
        self.label_norm: Optional[nn.Module] = None

        self.residue_key: Optional[nn.Linear] = None
        self.residue_value: Optional[nn.Linear] = None
        self.go_query: Optional[nn.Linear] = None
        self.go_key: Optional[nn.Linear] = None

        self.output_dim = self.term_bias_num_terms

        if protein_dim is not None and label_dim is not None:
            self._build(protein_dim, label_dim)

    def _debug_tensor(self, name: str, t: Optional[torch.Tensor]) -> None:
        if not self.debug or t is None:
            return

        with torch.no_grad():
            finite = torch.isfinite(t)
            finite_ratio = finite.float().mean().item() if t.numel() > 0 else 1.0

            if finite.any():
                tf = t[finite].float()
                msg = (
                    f"{self.debug_prefix} {name}: "
                    f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
                    f"min={tf.min().item():.4g} mean={tf.mean().item():.4g} "
                    f"max={tf.max().item():.4g} std={tf.std(unbiased=False).item():.4g} "
                    f"finite={finite_ratio:.4f}"
                )
            else:
                msg = (
                    f"{self.debug_prefix} {name}: "
                    f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
                    f"NO FINITE VALUES"
                )

            print(msg, flush=True)

    def _maybe_norm(self, dim: int) -> nn.Module:
        if self.pre_norm == "bn":
            return nn.BatchNorm1d(dim)
        if self.pre_norm == "ln":
            return nn.LayerNorm(dim)
        return nn.Identity()

    def _build(self, protein_dim: int, label_dim: int) -> None:
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)

        self.protein_norm = self._maybe_norm(self.protein_dim)
        self.label_norm = nn.LayerNorm(
            self.label_dim,
            eps=1e-5,
            elementwise_affine=False,
        )
        
        #self.label_norm = self._maybe_norm(self.label_dim)

        self.residue_key = nn.Linear(self.protein_dim, self.latent_dim)
        self.residue_value = nn.Linear(self.protein_dim, self.latent_dim)
        self.go_query = nn.Linear(self.label_dim, self.latent_dim)
        self.go_key = nn.Linear(self.label_dim, self.latent_dim)

        self._built = True

        if self.debug:
            print(
                f"{self.debug_prefix} built with "
                f"protein_dim={self.protein_dim}, label_dim={self.label_dim}, "
                f"latent_dim={self.latent_dim}",
                flush=True,
            )

    def _apply_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if isinstance(norm, nn.BatchNorm1d) and x.dim() == 3:
            b, l, d = x.shape
            return norm(x.reshape(b * l, d)).reshape(b, l, d)
        return norm(x)

    def _match_module_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        ref = next(self.parameters(), None)
        if ref is None:
            return tensor

        dtype = ref.dtype if tensor.is_floating_point() else tensor.dtype
        return tensor.to(device=ref.device, dtype=dtype)

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("GOResidueAttentionFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings

        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        if x.dim() != 3:
            raise ValueError(f"Expected residue embeddings (B, L, D), got {tuple(x.shape)}.")
        if y.dim() != 2:
            raise ValueError(f"Expected GO embeddings (C, D), got {tuple(y.shape)}.")

        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(device=x.device, dtype=x.dtype if x.is_floating_point() else None)

        if self.term_bias is not None and self.term_bias.numel() != y.shape[0]:
            raise ValueError(
                f"term_bias has {self.term_bias.numel()} terms, received {y.shape[0]} labels."
            )

        x = self._match_module_tensor(x)
        y = self._match_module_tensor(y)

        self._debug_tensor("x/raw", x)
        self._debug_tensor("y/raw", y)

        x = self._apply_norm(self.protein_norm, x)
        y = self.label_norm(y)

        self._debug_tensor("x/normed", x)
        self._debug_tensor("y/normed", y)

        residue_k = self.residue_key(x)
        residue_v = self.residue_value(x)
        go_q = self.go_query(y)
        go_k = self.go_key(y)

        self._debug_tensor("residue_k", residue_k)
        self._debug_tensor("residue_v", residue_v)
        self._debug_tensor("go_q", go_q)
        self._debug_tensor("go_k", go_k)

        scale = self.latent_dim ** -0.5
        attn_logits = torch.einsum("ch,blh->bcl", go_q, residue_k) * scale
        attn_logits = self._mask_padded_residues(attn_logits, embeddings, x.shape[1])

        self._debug_tensor("attn_logits", attn_logits)

        attn = F.softmax(attn_logits, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        self._debug_tensor("attn", attn)

        term_context = torch.einsum("bcl,blh->bch", attn, residue_v)

        self._debug_tensor("term_context/before_norm", term_context)

        term_context = F.normalize(term_context, dim=-1)
        go_k = F.normalize(go_k, dim=-1)

        self._debug_tensor("term_context/after_norm", term_context)
        self._debug_tensor("go_k/after_norm", go_k)

        scores = torch.einsum("bch,ch->bc", term_context, go_k)

        if self.term_bias is not None:
            scores = scores + self.term_bias.to(device=scores.device, dtype=scores.dtype)

        self._debug_tensor("scores", scores)

        srcs = []
        for source in (embeddings.sources, label_embeddings.sources):
            if source:
                srcs.extend(source if isinstance(source, list) else [source])

        return EmbeddingOutput(
            embeddings=scores,
            sources="go_residue_attention_fusion(" + ",".join(srcs) + ")"
            if srcs
            else "go_residue_attention_fusion",
        )

    def _mask_padded_residues(
        self,
        attn_logits: torch.Tensor,
        embeddings: EmbeddingOutput,
        seq_len: int,
    ) -> torch.Tensor:
        residue_indices = getattr(embeddings, "residue_indices", None)
        if residue_indices is None:
            return attn_logits

        lengths = torch.tensor(
            [len(indices) if indices is not None else seq_len for indices in residue_indices],
            device=attn_logits.device,
            dtype=torch.long,
        )

        positions = torch.arange(seq_len, device=attn_logits.device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)

        if self.debug:
            print(
                f"{self.debug_prefix} mask: "
                f"lengths min/mean/max="
                f"{lengths.min().item()}/{lengths.float().mean().item():.2f}/{lengths.max().item()}, "
                f"masked_ratio={mask.float().mean().item():.4f}",
                flush=True,
            )

        return attn_logits.masked_fill(
            mask.unsqueeze(1),
            torch.finfo(attn_logits.dtype).min,
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_residue_attention_fusion.GOResidueAttentionFusion",
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
            "pre_norm": self.pre_norm,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "debug": self.debug,
            "debug_prefix": self.debug_prefix,
        }


@dataclass
class GOResidueTorchAttentionFusionConfig(GOResidueAttentionFusionConfig):
    num_heads: int = 8

    def to_kwargs(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class GOResidueTorchAttentionFusion(GOResidueAttentionFusion):
    """
    Alternative implementation using nn.MultiheadAttention.

    Query  : GO embeddings, repeated per protein: (B, C, H)
    Key    : residue embeddings:                 (B, L, H)
    Value  : residue embeddings:                 (B, L, H)

    Output : GO-conditioned residue contexts:    (B, C, H)
    Scores : dot(context_c, go_key_c):            (B, C)
    """

    def __init__(
        self,
        latent_dim: int = 512,
        dropout: float = 0.1,
        pre_norm: Optional[str] = "ln",
        learn_term_bias: bool = True,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        num_heads: int = 8,
        debug: bool = False,
        debug_prefix: str = "[GOResidueTorchAttentionFusion]",
        **kwargs,
    ):
        self.num_heads = int(num_heads)

   
        super().__init__(
            latent_dim=latent_dim,
            dropout=dropout,
            pre_norm=pre_norm,
            learn_term_bias=learn_term_bias,
            term_bias_init=term_bias_init,
            term_bias_num_terms=term_bias_num_terms,
            protein_dim=protein_dim,
            label_dim=label_dim,
            debug=debug,
            debug_prefix=debug_prefix,
            **kwargs,
        )

    def _build(self, protein_dim: int, label_dim: int) -> None:
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)

        self.protein_norm = self._maybe_norm(self.protein_dim)
        self.label_norm = self._maybe_norm(self.label_dim)

        self.residue_key = nn.Linear(self.protein_dim, self.latent_dim)
        self.residue_value = nn.Linear(self.protein_dim, self.latent_dim)
        self.go_query = nn.Linear(self.label_dim, self.latent_dim)
        self.go_key = nn.Linear(self.label_dim, self.latent_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=self.latent_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )

        self.attn_norm = nn.LayerNorm(self.latent_dim)
        self.dropout_layer = nn.Dropout(self.dropout)

        self._built = True

        if self.debug:
            print(
                f"{self.debug_prefix} built with "
                f"protein_dim={self.protein_dim}, label_dim={self.label_dim}, "
                f"latent_dim={self.latent_dim}, num_heads={self.num_heads}",
                flush=True,
            )

    def _key_padding_mask(
        self,
        embeddings: EmbeddingOutput,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        residue_indices = getattr(embeddings, "residue_indices", None)
        if residue_indices is None:
            return None

        lengths = torch.tensor(
            [len(indices) if indices is not None else seq_len for indices in residue_indices],
            device=device,
            dtype=torch.long,
        )

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)

        if self.debug:
            print(
                f"{self.debug_prefix} key_padding_mask: "
                f"shape={tuple(mask.shape)} masked_ratio={mask.float().mean().item():.4f}",
                flush=True,
            )

        return mask

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("GOResidueTorchAttentionFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings

        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        if x.dim() != 3:
            raise ValueError(f"Expected residue embeddings (B, L, D), got {tuple(x.shape)}.")
        if y.dim() != 2:
            raise ValueError(f"Expected GO embeddings (C, D), got {tuple(y.shape)}.")

        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(device=x.device, dtype=x.dtype if x.is_floating_point() else None)

        if self.term_bias is not None and self.term_bias.numel() != y.shape[0]:
            raise ValueError(
                f"term_bias has {self.term_bias.numel()} terms, received {y.shape[0]} labels."
            )

        x = self._match_module_tensor(x)
        y = self._match_module_tensor(y)

        b, l, _ = x.shape
        c = y.shape[0]

        self._debug_tensor("x/raw", x)
        self._debug_tensor("y/raw", y)

        x = self._apply_norm(self.protein_norm, x)
        y = self.label_norm(y)

        residue_k = self.residue_key(x)
        residue_v = self.residue_value(x)
        go_q = self.go_query(y)
        go_k = self.go_key(y)

        query = go_q.unsqueeze(0).expand(b, c, self.latent_dim)

        key_padding_mask = self._key_padding_mask(
            embeddings=embeddings,
            batch_size=b,
            seq_len=l,
            device=x.device,
        )

        self._debug_tensor("query", query)
        self._debug_tensor("residue_k", residue_k)
        self._debug_tensor("residue_v", residue_v)

        attn_out, attn_weights = self.attention(
            query=query,
            key=residue_k,
            value=residue_v,
            key_padding_mask=key_padding_mask,
            need_weights=self.debug,
            average_attn_weights=False,
        )

        self._debug_tensor("term_context/before_norm", term_context)

        term_context = self.attn_norm(query + self.dropout_layer(attn_out))


        if self.debug and attn_weights is not None:
            self._debug_tensor("attn_weights", attn_weights)

        self._debug_tensor("term_context/after_norm", term_context)

        return EmbeddingOutput(
            embeddings=term_context,
            sources="go_conditioned_residue_attention"
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_residue_attention_fusion.GOResidueTorchAttentionFusion",
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
            "pre_norm": self.pre_norm,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "num_heads": self.num_heads,
            "debug": self.debug,
            "debug_prefix": self.debug_prefix,
        }
    
class GOAwareProteinAttentionFusion(GOResidueAttentionFusion):
    """
    Residues attend to GO embeddings.

    Input:
      residue embeddings: (B, L, Dp)
      GO embeddings:      (C, Dg)

    Attention:
      query = residues
      key/value = GO terms

    Output:
      one GO-aware protein representation: (B, H)
    """

    consumes_residue_embeddings = True

    def __init__(
        self,
        latent_dim: int = 512,
        dropout: float = 0.1,
        pre_norm: Optional[str] = "ln",
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        num_heads: int = 4,
        pooling: str = "masked_mean",
        debug: bool = True,
        debug_prefix: str = "[GOAwareProteinAttentionFusion]",
        **kwargs,
    ):
        self.num_heads = int(num_heads)
        self.pooling = pooling
        super().__init__(
            latent_dim=latent_dim,
            dropout=dropout,
            pre_norm=pre_norm,
            learn_term_bias=False,
            protein_dim=protein_dim,
            label_dim=label_dim,
            debug=debug,
            debug_prefix=debug_prefix,
            **kwargs,
        )

    def _build(self, protein_dim: int, label_dim: int) -> None:
        self.input_dropout = nn.Dropout(self.dropout)
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)

        self.protein_norm = self._maybe_norm(self.protein_dim)
        self.label_norm = self._maybe_norm(self.label_dim)

        self.protein_in = nn.Linear(self.protein_dim, self.latent_dim)
        self.label_in = nn.Linear(self.label_dim, self.latent_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=self.latent_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )

        self.attn_norm = nn.LayerNorm(self.latent_dim)
        self.dropout_layer = nn.Dropout(self.dropout)

        self.output_dim = self.latent_dim
        self._built = True

        if self.debug:
            print(
                f"{self.debug_prefix} built with "
                f"protein_dim={self.protein_dim}, label_dim={self.label_dim}, "
                f"latent_dim={self.latent_dim}, num_heads={self.num_heads}",
                flush=True,
            )

    def _residue_padding_mask(
        self,
        embeddings: EmbeddingOutput,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        residue_indices = getattr(embeddings, "residue_indices", None)
        if residue_indices is None:
            return None

        lengths = torch.tensor(
            [
                len(indices) if indices is not None else seq_len
                for indices in residue_indices
            ],
            device=device,
            dtype=torch.long,
        )

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)

        if self.debug:
            print(
                f"{self.debug_prefix} residue mask: "
                f"shape={tuple(mask.shape)} "
                f"masked_ratio={mask.float().mean().item():.4f}",
                flush=True,
            )

        return mask

    def _masked_mean_pool(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)

        valid = (~mask).unsqueeze(-1).to(dtype=x.dtype)
        return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

    def _masked_max_pool(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if mask is None:
            return x.max(dim=1).values

        x = x.masked_fill(mask.unsqueeze(-1), torch.finfo(x.dtype).min)
        return x.max(dim=1).values

    def _pool(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.pooling in {"mean", "masked_mean"}:
            return self._masked_mean_pool(x, mask)

        if self.pooling in {"max", "masked_max"}:
            return self._masked_max_pool(x, mask)

        if self.pooling == "meanmax":
            return torch.cat(
                [
                    self._masked_mean_pool(x, mask),
                    self._masked_max_pool(x, mask),
                ],
                dim=-1,
            )

        raise ValueError(f"Unknown pooling mode: {self.pooling}")

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("GOAwareProteinAttentionFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings

        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        if x.dim() != 3:
            raise ValueError(
                f"Expected residue embeddings of shape (B, L, D), got {tuple(x.shape)}."
            )

        if y.dim() != 2:
            raise ValueError(
                f"Expected GO embeddings of shape (C, D), got {tuple(y.shape)}."
            )

        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(device=x.device, dtype=x.dtype if x.is_floating_point() else None)

        x = self._match_module_tensor(x)
        y = self._match_module_tensor(y)

        b, l, _ = x.shape
        c = y.shape[0]

        self._debug_tensor("x/raw", x)
        self._debug_tensor("y/raw", y)

        x = self._apply_norm(self.protein_norm, x)
        y = self.label_norm(y)

        self._debug_tensor("x/normed", x)
        self._debug_tensor("y/normed", y)

        residue_tokens = self.protein_in(x)          # (B, L, H)
        go_tokens = self.label_in(y)                 # (C, H)

        residue_tokens = self.input_dropout(self.protein_in(x))
        go_tokens = self.input_dropout(self.label_in(y))

        go_tokens_batched = go_tokens.unsqueeze(0).expand(b, c, -1)

        residue_mask = self._residue_padding_mask(
            embeddings=embeddings,
            batch_size=b,
            seq_len=l,
            device=x.device,
        )

        self._debug_tensor("residue_tokens", residue_tokens)
        self._debug_tensor("go_tokens", go_tokens)

        attn_out, attn_weights = self.attention(
            query=residue_tokens,
            key=go_tokens_batched,
            value=go_tokens_batched,
            need_weights=self.debug,
            average_attn_weights=False,
        )

        self._debug_tensor("attn_out", attn_out)

        if self.debug and attn_weights is not None:
            self._debug_tensor("attn_weights", attn_weights)

        residue_context = self.attn_norm(
            residue_tokens + self.dropout_layer(attn_out)
        )  # (B, L, H)

        self._debug_tensor("residue_context", residue_context)

        protein_repr = self._pool(residue_context, residue_mask)

        self._debug_tensor("protein_repr", protein_repr)

        srcs = []
        for source in (embeddings.sources, label_embeddings.sources):
            if source:
                srcs.extend(source if isinstance(source, list) else [source])

        return EmbeddingOutput(
            embeddings=protein_repr,
            sources="go_aware_protein_attention_fusion(" + ",".join(srcs) + ")"
            if srcs
            else "go_aware_protein_attention_fusion",
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_residue_attention_fusion.GOAwareProteinAttentionFusion",
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
            "pre_norm": self.pre_norm,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "num_heads": self.num_heads,
            "pooling": self.pooling,
            "debug": self.debug,
            "debug_prefix": self.debug_prefix,
        }


@dataclass
class GOTermProteinDecoderFusionConfig(GOResidueAttentionFusionConfig):
    num_heads: int = 8
    num_decoder_layers: int = 2
    protein_encoder_layers: int = 1
    ff_dim: Optional[int] = None
    activation: str = "gelu"
    causal_go_attention: bool = True
    score_mode: str = "mlp"
    debug_prefix: str = "[GOTermProteinDecoderFusion]"

    def to_kwargs(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class GOTermProteinDecoderFusion(GOResidueAttentionFusion):
    """
    Hierarchical GO-term decoder over residue tokens.

    Unlike GOAwareProteinAttentionFusion, this module does not collapse the
    protein to one (B, H) vector. It keeps one hidden state per GO term:

      residues -> optional protein self-attention encoder -> (B, L, H)
      GO terms -> causal/self attention -> cross attention to residues -> (B, C, H)
      term scorer -> logits (B, C)
    """

    consumes_residue_embeddings = True

    def __init__(
        self,
        latent_dim: int = 512,
        dropout: float = 0.1,
        pre_norm: Optional[str] = "ln",
        learn_term_bias: bool = True,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        num_heads: int = 8,
        num_decoder_layers: int = 2,
        protein_encoder_layers: int = 1,
        ff_dim: Optional[int] = None,
        activation: str = "gelu",
        causal_go_attention: bool = True,
        score_mode: str = "mlp",
        debug: bool = False,
        debug_prefix: str = "[GOTermProteinDecoderFusion]",
        **kwargs,
    ):
        self.num_heads = int(num_heads)
        self.num_decoder_layers = int(num_decoder_layers)
        self.protein_encoder_layers = int(protein_encoder_layers)
        self.ff_dim = int(ff_dim) if ff_dim is not None else int(latent_dim) * 4
        self.activation = activation
        self.causal_go_attention = bool(causal_go_attention)
        self.score_mode = score_mode
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if int(latent_dim) % self.num_heads != 0:
            raise ValueError(
                f"latent_dim={latent_dim} must be divisible by num_heads={num_heads}."
            )
        if self.num_decoder_layers <= 0:
            raise ValueError("num_decoder_layers must be positive.")
        if self.protein_encoder_layers < 0:
            raise ValueError("protein_encoder_layers must be non-negative.")
        if self.score_mode not in {"dot", "linear", "mlp"}:
            raise ValueError("score_mode must be 'dot', 'linear', or 'mlp'.")

        super().__init__(
            latent_dim=latent_dim,
            dropout=dropout,
            pre_norm=pre_norm,
            learn_term_bias=learn_term_bias,
            term_bias_init=term_bias_init,
            term_bias_num_terms=term_bias_num_terms,
            protein_dim=protein_dim,
            label_dim=label_dim,
            debug=debug,
            debug_prefix=debug_prefix,
            **kwargs,
        )

    def _build(self, protein_dim: int, label_dim: int) -> None:
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)

        # self.protein_norm = self._maybe_norm(self.protein_dim)
        # self.label_norm = self._maybe_norm(self.label_dim)
        self.protein_norm = nn.LayerNorm(
            self.protein_dim,
            eps=1e-5,
            elementwise_affine=False,
        )
        self.label_norm = nn.LayerNorm(
            self.label_dim,
            eps=1e-5,
            elementwise_affine=False,
        )

        self.protein_in = nn.Linear(self.protein_dim, self.latent_dim)
        self.label_in = nn.Linear(self.label_dim, self.latent_dim)
        self.label_score_key = nn.Linear(self.label_dim, self.latent_dim)
        self.input_dropout = nn.Dropout(self.dropout)

        if self.protein_encoder_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_dim,
                dropout=self.dropout,
                activation=self.activation,
                batch_first=True,
                norm_first=True,
            )
            self.protein_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=self.protein_encoder_layers,
            )
        else:
            self.protein_encoder = nn.Identity()

        # self.decoder_layers = nn.ModuleList(
        #     [
        #         _TransformerTermDecoderLayer(
        #             latent_dim=self.latent_dim,
        #             num_heads=self.num_heads,
        #             ff_dim=self.ff_dim,
        #             dropout=self.dropout,
        #             activation=self.activation,
        #         )
        #         for _ in range(self.num_decoder_layers)
        #     ]
        # )
        self.decoder_layers = nn.ModuleList(
            [
                _TransformerTermDecoderLayer(
                    latent_dim=self.latent_dim,
                    num_heads=self.num_heads,
                    ff_dim=self.ff_dim,
                    dropout=self.dropout,
                    activation=self.activation,
                    residual_scale=0.5,
                )
                for _ in range(self.num_decoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.latent_dim)
        if self.score_mode == "mlp":
            self.output_head = nn.Sequential(
                nn.Linear(self.latent_dim, self.latent_dim),
                nn.GELU(),
                nn.Linear(self.latent_dim, 1),
            )
        elif self.score_mode == "linear":
            self.output_head = nn.Linear(self.latent_dim, 1)
        else:
            self.output_head = None

        self.output_dim = self.term_bias_num_terms
        self._built = True

        if self.debug:
            print(
                f"{self.debug_prefix} built with protein_dim={self.protein_dim}, "
                f"label_dim={self.label_dim}, latent_dim={self.latent_dim}, "
                f"num_heads={self.num_heads}, num_decoder_layers={self.num_decoder_layers}, "
                f"protein_encoder_layers={self.protein_encoder_layers}",
                flush=True,
            )

    def _residue_padding_mask(
        self,
        embeddings: EmbeddingOutput,
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        residue_indices = getattr(embeddings, "residue_indices", None)
        if residue_indices is None:
            return None

        lengths = torch.tensor(
            [len(indices) if indices is not None else seq_len for indices in residue_indices],
            device=device,
            dtype=torch.long,
        )
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)

        if self.debug:
            print(
                f"{self.debug_prefix} residue mask: "
                f"shape={tuple(mask.shape)} masked_ratio={mask.float().mean().item():.4f}",
                flush=True,
            )

        return mask

    def _go_self_attention_mask(
        self,
        num_terms: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if not self.causal_go_attention:
            return None
        return torch.triu(
            torch.ones(num_terms, num_terms, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("GOTermProteinDecoderFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings

        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        if x.dim() != 3:
            raise ValueError(
                f"Expected residue embeddings of shape (B, L, D), got {tuple(x.shape)}."
            )
        if y.dim() != 2:
            raise ValueError(
                f"Expected GO embeddings of shape (C, D), got {tuple(y.shape)}."
            )

        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(device=x.device, dtype=x.dtype if x.is_floating_point() else None)

        if self.term_bias is not None and self.term_bias.numel() != y.shape[0]:
            raise ValueError(
                f"term_bias has {self.term_bias.numel()} terms, received {y.shape[0]} labels."
            )

        x = self._match_module_tensor(x)
        y = self._match_module_tensor(y)

        b, l, _ = x.shape
        c = y.shape[0]

        x = self._apply_norm(self.protein_norm, x)

        y = self.label_norm(y)


        protein_tokens = self.protein_in(x)
        protein_tokens = self.input_dropout(protein_tokens)


        term_states = self.input_dropout(self.label_in(y)).unsqueeze(0).expand(b, c, -1)
        label_score_key = self.label_score_key(y)

        residue_mask = self._residue_padding_mask(
            embeddings=embeddings,
            seq_len=l,
            device=x.device,
        )
        if isinstance(self.protein_encoder, nn.Identity):
            protein_tokens = self.protein_encoder(protein_tokens)
        else:
            protein_tokens = self.protein_encoder(
                protein_tokens,
                src_key_padding_mask=residue_mask,
            )

        go_mask = self._go_self_attention_mask(c, x.device)

        self._debug_tensor("protein_tokens", protein_tokens)
        self._debug_tensor("term_states/input", term_states)

        for layer_idx, layer in enumerate(self.decoder_layers):
            term_states, self_weights, cross_weights = layer(
                term_states,
                protein_tokens,
                self_attn_mask=go_mask,
                protein_key_padding_mask=residue_mask,
                need_weights=self.debug,
            )
            if self.debug:
                self._debug_tensor(f"term_states/layer_{layer_idx}", term_states)
                self._debug_tensor(f"go_self_attn/layer_{layer_idx}", self_weights)
                self._debug_tensor(f"protein_cross_attn/layer_{layer_idx}", cross_weights)

        term_states = self.final_norm(term_states)

        if self.score_mode in {"linear", "mlp"}:
            scores = self.output_head(term_states).squeeze(-1)
        else:
            term_states_norm = F.normalize(term_states, dim=-1)
            label_score_key = F.normalize(label_score_key, dim=-1)
            scores = torch.einsum("bch,ch->bc", term_states_norm, label_score_key)

        if self.term_bias is not None:
            scores = scores + self.term_bias.to(device=scores.device, dtype=scores.dtype)

        self._debug_tensor("scores", scores)

        srcs = []
        for source in (embeddings.sources, label_embeddings.sources):
            if source:
                srcs.extend(source if isinstance(source, list) else [source])

        return EmbeddingOutput(
            embeddings=scores,
            sources="go_term_protein_decoder_fusion(" + ",".join(srcs) + ")"
            if srcs
            else "go_term_protein_decoder_fusion",
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_residue_attention_fusion.GOTermProteinDecoderFusion",
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
            "pre_norm": self.pre_norm,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "num_heads": self.num_heads,
            "num_decoder_layers": self.num_decoder_layers,
            "protein_encoder_layers": self.protein_encoder_layers,
            "ff_dim": self.ff_dim,
            "activation": self.activation,
            "causal_go_attention": self.causal_go_attention,
            "score_mode": self.score_mode,
            "debug": self.debug,
            "debug_prefix": self.debug_prefix,
        }


from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from einops import rearrange, repeat
from transformers.models.bert.modeling_bert import BertConfig, BertEncoder


@dataclass
class GOTermBERTDecoderFusionConfig(GOResidueAttentionFusionConfig):
    num_heads: int = 4
    num_encoder_layers: int = 0      # use 0 first; then try 1
    num_decoder_layers: int = 1
    ff_dim: Optional[int] = None
    activation: str = "gelu"
    causal_go_attention: bool = True
    score_mode: str = "mlp"
    debug_prefix: str = "[GOTermBERTDecoderFusion]"

    def to_kwargs(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class GOTermBERTDecoderFusion(GOResidueAttentionFusion):
    """
    BERT-style STAR-GO fusion.

    residue embeddings: (B, L, Dp)
    GO embeddings:      (C, Dg)

    residue encoder:
        protein_tokens -> BertEncoder

    GO decoder:
        GO states cross-attend to encoded residue tokens

    output:
        logits (B, C)
    """

    consumes_residue_embeddings = True

    def __init__(
        self,
        latent_dim: int = 256,
        dropout: float = 0.0,
        pre_norm: Optional[str] = "ln",
        learn_term_bias: bool = True,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        num_heads: int = 4,
        num_encoder_layers: int = 0,
        num_decoder_layers: int = 1,
        ff_dim: Optional[int] = None,
        activation: str = "gelu",
        causal_go_attention: bool = True,
        score_mode: str = "mlp",
        debug: bool = False,
        debug_prefix: str = "[GOTermBERTDecoderFusion]",
        **kwargs,
    ):
        self.num_heads = int(num_heads)
        self.num_encoder_layers = int(num_encoder_layers)
        self.num_decoder_layers = int(num_decoder_layers)
        self.ff_dim = int(ff_dim) if ff_dim is not None else int(latent_dim) * 4
        self.activation = activation
        self.causal_go_attention = bool(causal_go_attention)
        self.score_mode = score_mode

        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if latent_dim % self.num_heads != 0:
            raise ValueError(
                f"latent_dim={latent_dim} must be divisible by num_heads={num_heads}."
            )
        if self.num_encoder_layers < 0:
            raise ValueError("num_encoder_layers must be >= 0.")
        if self.num_decoder_layers <= 0:
            raise ValueError("num_decoder_layers must be > 0.")
        if self.score_mode not in {"mlp", "linear"}:
            raise ValueError("This implementation supports score_mode='mlp' or 'linear'.")

        super().__init__(
            latent_dim=latent_dim,
            dropout=dropout,
            pre_norm=pre_norm,
            learn_term_bias=learn_term_bias,
            term_bias_init=term_bias_init,
            term_bias_num_terms=term_bias_num_terms,
            protein_dim=protein_dim,
            label_dim=label_dim,
            debug=debug,
            debug_prefix=debug_prefix,
            **kwargs,
        )

    def _build(self, protein_dim: int, label_dim: int) -> None:
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)

        # Non-affine input norms avoid learned norm scale/bias becoming first NaN victims.
        self.protein_norm = nn.LayerNorm(
            self.protein_dim, eps=1e-5, elementwise_affine=False
        )
        self.label_norm = nn.LayerNorm(
            self.label_dim, eps=1e-5, elementwise_affine=False
        )

        self.seq_projection = nn.Linear(self.protein_dim, self.latent_dim)
        self.go_projection = nn.Linear(self.label_dim, self.latent_dim)

        # Optional key used only if you later add dot scoring.
        self.label_score_key = nn.Linear(self.label_dim, self.latent_dim)

        self.input_dropout = nn.Dropout(self.dropout)

        encoder_config = BertConfig(
            hidden_size=self.latent_dim,
            num_hidden_layers=self.num_encoder_layers,
            num_attention_heads=self.num_heads,
            intermediate_size=self.ff_dim,
            hidden_dropout_prob=self.dropout,
            attention_probs_dropout_prob=self.dropout,
            hidden_act=self.activation,
            layer_norm_eps=1e-5,
            _attn_implementation="sdpa",
        )

        decoder_config = BertConfig(
            hidden_size=self.latent_dim,
            num_hidden_layers=self.num_decoder_layers,
            num_attention_heads=self.num_heads,
            intermediate_size=self.ff_dim,
            hidden_dropout_prob=self.dropout,
            attention_probs_dropout_prob=self.dropout,
            hidden_act=self.activation,
            layer_norm_eps=1e-5,
            is_decoder=True,
            add_cross_attention=True,
            _attn_implementation="sdpa",
        )

        self.encoder = BertEncoder(encoder_config)
        self.decoder = BertEncoder(decoder_config)

        if self.score_mode == "mlp":
            self.output_head = nn.Sequential(
                nn.Linear(self.latent_dim, self.latent_dim),
                nn.GELU(),
                nn.Linear(self.latent_dim, 1),
            )
        else:
            self.output_head = nn.Linear(self.latent_dim, 1)

        self._reset_parameters()

        self.output_dim = self.term_bias_num_terms
        self._built = True

        if self.debug:
            print(
                f"{self.debug_prefix} built with protein_dim={self.protein_dim}, "
                f"label_dim={self.label_dim}, latent_dim={self.latent_dim}, "
                f"num_encoder_layers={self.num_encoder_layers}, "
                f"num_decoder_layers={self.num_decoder_layers}, "
                f"num_heads={self.num_heads}",
                flush=True,
            )

    def _reset_parameters(self) -> None:
        for module in [self.seq_projection, self.go_projection, self.label_score_key]:
            nn.init.xavier_uniform_(module.weight, gain=0.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        for module in self.output_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _residue_padding_mask(
        self,
        embeddings: EmbeddingOutput,
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        residue_indices = getattr(embeddings, "residue_indices", None)
        if residue_indices is None:
            return None

        lengths = torch.tensor(
            [len(indices) if indices is not None else seq_len for indices in residue_indices],
            device=device,
            dtype=torch.long,
        )

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)  # True = padded

        if self.debug:
            print(
                f"{self.debug_prefix} residue mask: "
                f"shape={tuple(mask.shape)} masked_ratio={mask.float().mean().item():.4f}",
                flush=True,
            )

        return mask

    def _safe(self, x: torch.Tensor, clamp: float = 20.0) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp)
        return x.clamp(-clamp, clamp)

    def _make_seq_attention_mask(
        self,
        residue_mask: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        BERT extended mask.
        Input residue_mask: True = padded.
        Output shape: (B, 1, 1, L), 0 = visible, finfo.min = masked.
        """
        if residue_mask is None:
            valid = torch.ones(batch_size, seq_len, device=device, dtype=dtype)
        else:
            valid = (~residue_mask).to(dtype=dtype)

        if (valid.sum(dim=1) == 0).any():
            raise RuntimeError("At least one protein has all residues masked.")

        mask = valid[:, None, None, :]
        mask = torch.where(
            mask == 1.0,
            torch.zeros_like(mask),
            torch.full_like(mask, torch.finfo(dtype).min),
        )
        return mask

    def _make_go_attention_mask(
        self,
        batch_size: int,
        num_terms: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        BERT decoder self-attention mask.
        Output shape: (B, 1, C, C), 0 = visible, finfo.min = masked.
        """
        if not self.causal_go_attention:
            return torch.zeros(
                batch_size, 1, 1, num_terms, device=device, dtype=dtype
            )

        term_ids = torch.arange(num_terms, device=device)

        # visible[i, j] = True if term i can attend to term j
        visible = term_ids.view(1, 1, num_terms) <= term_ids.view(1, num_terms, 1)
        visible = visible.expand(batch_size, num_terms, num_terms)

        mask = visible[:, None, :, :].to(dtype=dtype)
        mask = torch.where(
            mask == 1.0,
            torch.zeros_like(mask),
            torch.full_like(mask, torch.finfo(dtype).min),
        )
        return mask

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("GOTermBERTDecoderFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings

        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        if x.dim() != 3:
            raise ValueError(
                f"Expected residue embeddings of shape (B, L, D), got {tuple(x.shape)}."
            )
        if y.dim() != 2:
            raise ValueError(
                f"Expected GO embeddings of shape (C, D), got {tuple(y.shape)}."
            )

        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(device=x.device, dtype=x.dtype if x.is_floating_point() else None)

        if self.term_bias is not None and self.term_bias.numel() != y.shape[0]:
            raise ValueError(
                f"term_bias has {self.term_bias.numel()} terms, received {y.shape[0]} labels."
            )

        x = self._match_module_tensor(x)
        y = self._match_module_tensor(y)

        b, l, _ = x.shape
        c = y.shape[0]

        self._debug_tensor("x/raw", x)
        self._debug_tensor("y/raw", y)

        residue_mask = self._residue_padding_mask(
            embeddings=embeddings,
            seq_len=l,
            device=x.device,
        )

        # Normalize raw inputs.
        x = self._safe(self.protein_norm(x), clamp=20.0)
        y = self._safe(self.label_norm(y), clamp=20.0)

        # Project.
        seq_hidden = self._safe(self.seq_projection(x), clamp=20.0)
        seq_hidden = self.input_dropout(seq_hidden)

        go_hidden = self._safe(self.go_projection(y), clamp=20.0)
        go_hidden = self.input_dropout(go_hidden)
        go_hidden = go_hidden.unsqueeze(0).expand(b, c, -1).contiguous()

        self._debug_tensor("seq_hidden/input", seq_hidden)
        self._debug_tensor("go_hidden/input", go_hidden)

        seq_attention_mask = self._make_seq_attention_mask(
            residue_mask=residue_mask,
            batch_size=b,
            seq_len=l,
            device=seq_hidden.device,
            dtype=seq_hidden.dtype,
        )

        go_attention_mask = self._make_go_attention_mask(
            batch_size=b,
            num_terms=c,
            device=go_hidden.device,
            dtype=go_hidden.dtype,
        )

        # Encode sequence/residue tokens.
        if self.num_encoder_layers > 0:
            encoder_outputs = self.encoder(
                hidden_states=seq_hidden,
                attention_mask=seq_attention_mask,
                return_dict=True,
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state
        else:
            encoder_hidden_states = seq_hidden

        encoder_hidden_states = self._safe(encoder_hidden_states, clamp=20.0)
        self._debug_tensor("encoder_hidden_states", encoder_hidden_states)

        # Decode GO terms with cross-attention to residue tokens.
        decoder_outputs = self.decoder(
            hidden_states=go_hidden,
            attention_mask=go_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=seq_attention_mask,
            return_dict=True,
        )

        decoder_hidden_states = self._safe(
            decoder_outputs.last_hidden_state,
            clamp=20.0,
        )
        self._debug_tensor("decoder_hidden_states", decoder_hidden_states)

        scores = self.output_head(decoder_hidden_states).squeeze(-1)
        scores = self._safe(scores, clamp=50.0)

        if self.term_bias is not None:
            scores = scores + self.term_bias.to(device=scores.device, dtype=scores.dtype)

        self._debug_tensor("scores", scores)

        srcs = []
        for source in (embeddings.sources, label_embeddings.sources):
            if source:
                srcs.extend(source if isinstance(source, list) else [source])

        return EmbeddingOutput(
            embeddings=scores,
            sources="go_term_bert_decoder_fusion(" + ",".join(srcs) + ")"
            if srcs
            else "go_term_bert_decoder_fusion",
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_residue_attention_fusion.GOTermBERTDecoderFusion",
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
            "pre_norm": self.pre_norm,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "num_heads": self.num_heads,
            "num_encoder_layers": self.num_encoder_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "ff_dim": self.ff_dim,
            "activation": self.activation,
            "causal_go_attention": self.causal_go_attention,
            "score_mode": self.score_mode,
            "debug": self.debug,
            "debug_prefix": self.debug_prefix,
        }

