"""Tests for architecture building blocks: MLP, CNN, Transformer."""

import pytest
import torch
import torch.nn as nn

from profuse.models.architectures.mlp import MLPArchitecture
from profuse.models.architectures.cnn import MultiKernelCNN
from profuse.models.architectures.transformer import (
    SinusoidalPositionalEncoding,
    TransformerEncoderArchitecture,
    TransformerDecoderArchitecture,
)


# ── MLP ──────────────────────────────────────────────────────────────────────

class TestMLPArchitecture:

    def test_construction_and_output_shape(self):
        mlp = MLPArchitecture(input_dim=64, output_dim=10, hidden_dims=[32, 16])
        out = mlp(torch.randn(4, 64))
        assert out.shape == (4, 10)

    def test_no_hidden(self):
        mlp = MLPArchitecture(input_dim=64, output_dim=10, hidden_dims=[])
        out = mlp(torch.randn(2, 64))
        assert out.shape == (2, 10)

    @pytest.mark.parametrize("act", ["relu", "gelu", "tanh", "silu"])
    def test_activations(self, act):
        mlp = MLPArchitecture(input_dim=32, output_dim=8, hidden_dims=[16], activation=act)
        out = mlp(torch.randn(2, 32))
        assert out.shape == (2, 8)

    def test_unsupported_activation_raises(self):
        with pytest.raises(ValueError, match="Unsupported activation"):
            MLPArchitecture(input_dim=32, output_dim=8, hidden_dims=[16], activation="bad")

    def test_get_config(self):
        mlp = MLPArchitecture(input_dim=64, output_dim=10, hidden_dims=[32], dropout=0.2, activation="gelu")
        cfg = mlp.get_config()
        assert cfg["hidden_dims"] == [32]
        assert cfg["dropout"] == 0.2
        assert cfg["activation"] == "gelu"

    def test_gradient_flow(self):
        mlp = MLPArchitecture(input_dim=16, output_dim=4, hidden_dims=[8])
        x = torch.randn(2, 16, requires_grad=True)
        out = mlp(x)
        out.sum().backward()
        assert x.grad is not None


# ── MultiKernelCNN ───────────────────────────────────────────────────────────

class TestMultiKernelCNN:

    def test_output_shape_default_kernels(self):
        cnn = MultiKernelCNN(in_channels=23, nb_filters=64, min_kernel=8, max_kernel=32, step=8)
        x = torch.randn(2, 100, 23)  # (B, L, C)
        out = cnn(x)
        n_kernels = len(cnn.kernel_sizes)
        assert out.shape == (2, 64 * n_kernels)

    def test_explicit_kernel_sizes(self):
        cnn = MultiKernelCNN(in_channels=23, nb_filters=128, kernel_sizes=[9, 17, 33])
        x = torch.randn(4, 200, 23)
        out = cnn(x)
        assert out.shape == (4, 128 * 3)

    def test_masked_global_max(self):
        cnn = MultiKernelCNN(in_channels=23, nb_filters=64, kernel_sizes=[9])
        x = torch.randn(2, 50, 23)
        lengths = torch.tensor([30, 50])
        out = cnn(x, lengths=lengths)
        assert out.shape == (2, 64)

    def test_output_dim_attribute(self):
        cnn = MultiKernelCNN(in_channels=23, nb_filters=64, kernel_sizes=[9, 17])
        assert cnn.output_dim == 64 * 2

    def test_empty_kernels_fallback_to_defaults(self):
        """Empty kernel_sizes falls through to default range — still builds."""
        cnn = MultiKernelCNN(in_channels=23, nb_filters=64, kernel_sizes=[])
        assert cnn.output_dim > 0

    def test_invalid_range_raises(self):
        with pytest.raises(ValueError, match="positive"):
            MultiKernelCNN(in_channels=23, nb_filters=64, kernel_sizes=[], min_kernel=0)


# ── Positional Encoding ─────────────────────────────────────────────────────

class TestSinusoidalPositionalEncoding:

    def test_same_shape_out(self):
        pe = SinusoidalPositionalEncoding(d_model=64, max_len=512, dropout=0.0)
        x = torch.randn(2, 100, 64)
        out = pe(x)
        assert out.shape == x.shape

    def test_adds_positional_signal(self):
        pe = SinusoidalPositionalEncoding(d_model=64, max_len=512, dropout=0.0)
        x = torch.zeros(1, 10, 64)
        out = pe(x)
        # output should not be all zeros because PE is added
        assert out.abs().sum() > 0


# ── Transformer Encoder ─────────────────────────────────────────────────────

class TestTransformerEncoderArchitecture:

    def test_output_shape(self):
        enc = TransformerEncoderArchitecture(
            input_dim=64, output_dim=32, num_heads=4, num_layers=2, dim_feedforward=128
        )
        x = torch.randn(2, 20, 64)
        out = enc(x)
        assert out.shape == (2, 20, 32)

    def test_with_padding_mask(self):
        enc = TransformerEncoderArchitecture(
            input_dim=64, output_dim=32, num_heads=4, num_layers=1
        )
        x = torch.randn(2, 10, 64)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0, 5:] = True  # mask last 5 of first sequence
        out = enc(x, src_key_padding_mask=mask)
        assert out.shape == (2, 10, 32)

    def test_pre_norm(self):
        enc = TransformerEncoderArchitecture(
            input_dim=64, output_dim=32, num_heads=4, num_layers=1, pre_norm=True
        )
        out = enc(torch.randn(2, 10, 64))
        assert out.shape == (2, 10, 32)

    def test_get_config(self):
        enc = TransformerEncoderArchitecture(
            input_dim=64, output_dim=32, num_heads=4, num_layers=2
        )
        cfg = enc.get_config()
        assert cfg["num_heads"] == 4
        assert cfg["num_layers"] == 2


# ── Transformer Decoder ─────────────────────────────────────────────────────

class TestTransformerDecoderArchitecture:

    def test_output_shape(self):
        dec = TransformerDecoderArchitecture(
            input_dim=64, output_dim=32, memory_dim=128, num_heads=4, num_layers=2
        )
        tgt = torch.randn(2, 10, 64)
        mem = torch.randn(2, 20, 128)
        out = dec(tgt, mem)
        assert out.shape == (2, 10, 32)

    def test_with_masks(self):
        dec = TransformerDecoderArchitecture(
            input_dim=64, output_dim=32, memory_dim=128, num_heads=4, num_layers=1
        )
        tgt = torch.randn(2, 10, 64)
        mem = torch.randn(2, 20, 128)
        tgt_mask = torch.zeros(2, 10, dtype=torch.bool)
        tgt_mask[0, 5:] = True
        mem_mask = torch.zeros(2, 20, dtype=torch.bool)
        out = dec(tgt, mem, tgt_key_padding_mask=tgt_mask, memory_key_padding_mask=mem_mask)
        assert out.shape == (2, 10, 32)

    def test_get_config(self):
        dec = TransformerDecoderArchitecture(
            input_dim=64, output_dim=32, memory_dim=128, num_heads=4, num_layers=3
        )
        cfg = dec.get_config()
        assert cfg["num_layers"] == 3
        assert cfg["memory_dim"] == 128
