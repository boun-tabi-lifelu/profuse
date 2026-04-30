from dataclasses import dataclass
from profuse.models.schema.outputs import EmbeddingOutput
from .base import BaseFusion, BaseFusionConfig
from typing import Optional, Dict, Any
import torch
import torch.nn as nn

@dataclass
class GOGlobalProteinDecoderFusionConfig(BaseFusionConfig):
    latent_dim: int = 256
    dropout: float = 0.1
    pre_norm: Optional[str] = "ln"
    learn_term_bias: bool = True
    term_bias_init: float = 0.0
    term_bias_num_terms: Optional[int] = None
    protein_dim: Optional[int] = None
    label_dim: Optional[int] = None
    num_heads: int = 4
    num_decoder_layers: int = 2
    ff_dim: Optional[int] = None
    activation: str = "gelu"
    score_mode: str = "mlp"
    residual_scale: float = 0.5
    debug: bool = False
    debug_prefix: str = "[GOGlobalProteinDecoderFusion]"

    def to_kwargs(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class _GlobalProteinDecoderLayer(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        residual_scale: float = 0.5,
    ):
        super().__init__()
        self.residual_scale = residual_scale

        self.self_norm = nn.LayerNorm(latent_dim, eps=1e-5)
        self.cross_norm = nn.LayerNorm(latent_dim, eps=1e-5)
        self.ff_norm = nn.LayerNorm(latent_dim, eps=1e-5)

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

    def forward(
        self,
        term_states: torch.Tensor,
        protein_token: torch.Tensor,
    ) -> torch.Tensor:
        # term_states: (B, C, H)
        # protein_token: (B, 1, H)

        q = self.self_norm(term_states)
        self_out, _ = self.self_attn(
            query=q,
            key=q,
            value=q,
            need_weights=False,
        )
        term_states = term_states + self.residual_scale * self.dropout(self_out)

        q = self.cross_norm(term_states)
        cross_out, _ = self.cross_attn(
            query=q,
            key=protein_token,
            value=protein_token,
            need_weights=False,
        )
        term_states = term_states + self.residual_scale * self.dropout(cross_out)

        ff_out = self.ff(self.ff_norm(term_states))
        term_states = term_states + self.residual_scale * self.dropout(ff_out)

        return term_states


class GOGlobalProteinDecoderFusion(BaseFusion):
    """
    Global protein embedding + GO-term decoder.

    Input:
        protein embedding: (B, Dp)
        GO embeddings:     (C, Dg)

    Decoder:
        GO terms self-attend, then cross-attend to one global protein token.

    Output:
        logits: (B, C)
    """

    def __init__(
        self,
        latent_dim: int = 256,
        dropout: float = 0.1,
        pre_norm: Optional[str] = "ln",
        learn_term_bias: bool = True,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        num_heads: int = 4,
        num_decoder_layers: int = 2,
        ff_dim: Optional[int] = None,
        activation: str = "gelu",
        score_mode: str = "mlp",
        residual_scale: float = 0.5,
        debug: bool = False,
        debug_prefix: str = "[GOGlobalProteinDecoderFusion]",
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

        self.num_heads = int(num_heads)
        self.num_decoder_layers = int(num_decoder_layers)
        self.ff_dim = int(ff_dim) if ff_dim is not None else self.latent_dim * 4
        self.activation = activation
        self.score_mode = score_mode
        self.residual_scale = float(residual_scale)
        self.debug = bool(debug)
        self.debug_prefix = debug_prefix

        if self.latent_dim % self.num_heads != 0:
            raise ValueError(
                f"latent_dim={self.latent_dim} must be divisible by num_heads={self.num_heads}."
            )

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
                print(
                    f"{self.debug_prefix} {name}: "
                    f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
                    f"min={tf.min().item():.4g} mean={tf.mean().item():.4g} "
                    f"max={tf.max().item():.4g} std={tf.std(unbiased=False).item():.4g} "
                    f"finite={finite_ratio:.4f}",
                    flush=True,
                )
            else:
                print(
                    f"{self.debug_prefix} {name}: "
                    f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
                    f"NO FINITE VALUES",
                    flush=True,
                )

    def _maybe_norm(self, dim: int) -> nn.Module:
        if self.pre_norm == "ln":
            return nn.LayerNorm(dim, eps=1e-5, elementwise_affine=False)
        if self.pre_norm == "bn":
            return nn.BatchNorm1d(dim)
        return nn.Identity()

    def _match_module_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        ref = next(self.parameters(), None)
        if ref is None:
            return tensor

        dtype = ref.dtype if tensor.is_floating_point() else tensor.dtype
        return tensor.to(device=ref.device, dtype=dtype)


    def _build(self, protein_dim: int, label_dim: int) -> None:
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)

        self.protein_norm = self._maybe_norm(self.protein_dim)
        self.label_norm = self._maybe_norm(self.label_dim)

        self.protein_in = nn.Linear(self.protein_dim, self.latent_dim)
        self.label_in = nn.Linear(self.label_dim, self.latent_dim)

        self.input_dropout = nn.Dropout(self.dropout)

        self.decoder_layers = nn.ModuleList(
            [
                _GlobalProteinDecoderLayer(
                    latent_dim=self.latent_dim,
                    num_heads=self.num_heads,
                    ff_dim=self.ff_dim,
                    dropout=self.dropout,
                    activation=self.activation,
                    residual_scale=self.residual_scale,
                )
                for _ in range(self.num_decoder_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(self.latent_dim, eps=1e-5)

        if self.score_mode == "mlp":
            self.output_head = nn.Sequential(
                nn.Linear(self.latent_dim, self.latent_dim),
                nn.GELU(),
                nn.Linear(self.latent_dim, 1),
            )
        elif self.score_mode == "linear":
            self.output_head = nn.Linear(self.latent_dim, 1)
        else:
            raise ValueError("score_mode must be 'mlp' or 'linear'.")

        self._reset_parameters()
        self._built = True

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        if label_embeddings is None:
            raise ValueError("GOGlobalProteinDecoderFusion requires label_embeddings.")

        x = embeddings.embeddings
        y = label_embeddings.embeddings

        if isinstance(x, list):
            x = torch.stack(x)
        if isinstance(y, list):
            y = torch.stack(y)

        # This class expects GLOBAL protein embeddings.
        if x.dim() == 3:
            # Fallback: if residue embeddings accidentally arrive, mean-pool them.
            x = x.mean(dim=1)

        if x.dim() != 2:
            raise ValueError(
                f"Expected global protein embeddings of shape (B, D), got {tuple(x.shape)}."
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

        b = x.shape[0]
        c = y.shape[0]

        self._debug_tensor("x/raw_global", x)
        self._debug_tensor("y/raw_go", y)

        protein_token = self.protein_in(x).unsqueeze(1)  # (B, 1, H)

        term_states = self.label_in(y)  # (C, H)
        term_states = term_states.unsqueeze(0).expand(b, c, -1).contiguous()

        self._debug_tensor("protein_token", protein_token)
        self._debug_tensor("term_states/input", term_states)

        for layer_idx, layer in enumerate(self.decoder_layers):
            term_states = layer(term_states, protein_token)
            self._debug_tensor(f"term_states/layer_{layer_idx}", term_states)

        term_states = self.final_norm(term_states)

        scores = self.output_head(term_states).squeeze(-1)

        if self.term_bias is not None:
            scores = scores + self.term_bias.to(device=scores.device, dtype=scores.dtype)

        self._debug_tensor("scores", scores)

        srcs = []
        for source in (embeddings.sources, label_embeddings.sources):
            if source:
                srcs.extend(source if isinstance(source, list) else [source])

        return EmbeddingOutput(
            embeddings=scores,
            sources="go_global_protein_decoder_fusion(" + ",".join(srcs) + ")"
            if srcs
            else "go_global_protein_decoder_fusion",
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_global_fusion.GOGlobalProteinDecoderFusion",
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
            "ff_dim": self.ff_dim,
            "activation": self.activation,
            "score_mode": self.score_mode,
            "residual_scale": self.residual_scale,
            "debug": self.debug,
            "debug_prefix": self.debug_prefix,
        }
