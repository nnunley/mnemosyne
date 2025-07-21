"""
Tests for shared neural network components.

This test module validates the consolidated neural network components
to ensure they work correctly and maintain backward compatibility.
"""

import math

import pytest
import torch
import torch.nn as nn

from src.models.shared_components import (
    FeedForward,
    MultiHeadAttention,
    RMSNorm,
    RotaryPositionalEmbedding,
    TransformerBlock,
    count_parameters,
    create_transformer_stack,
    initialize_weights,
)


class TestRMSNorm:
    """Test RMSNorm implementation."""

    def test_initialization(self):
        """Test RMSNorm initialization."""
        dim = 768
        norm = RMSNorm(dim)

        assert norm.eps == 1e-6
        assert norm.weight.shape == (dim,)
        assert torch.allclose(norm.weight, torch.ones(dim))

    def test_forward_pass(self):
        """Test RMSNorm forward pass."""
        batch_size, seq_len, dim = 2, 10, 768
        norm = RMSNorm(dim)

        x = torch.randn(batch_size, seq_len, dim)
        output = norm(x)

        # Check output shape
        assert output.shape == x.shape

        # Check that output is normalized (approximately)
        # RMS of output should be close to 1
        rms = torch.sqrt(output.pow(2).mean(-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)

    def test_backward_compatibility(self):
        """Test that RMSNorm is backward compatible."""
        # Should be importable from components.py for backward compatibility
        from src.models.components import RMSNorm as LegacyRMSNorm

        dim = 512
        norm1 = RMSNorm(dim)
        norm2 = LegacyRMSNorm(dim)

        x = torch.randn(2, 10, dim)

        # Should produce the same output
        output1 = norm1(x)
        output2 = norm2(x)

        assert torch.allclose(output1, output2, atol=1e-6)


class TestRotaryPositionalEmbedding:
    """Test RotaryPositionalEmbedding implementation."""

    def test_initialization(self):
        """Test RoPE initialization."""
        dim = 64
        rope = RotaryPositionalEmbedding(dim)

        assert rope.dim == dim
        assert rope.max_seq_len == 2048
        assert rope.base == 10000.0

    def test_forward_pass(self):
        """Test RoPE forward pass."""
        batch_size, seq_len, num_heads, head_dim = 2, 8, 12, 64
        rope = RotaryPositionalEmbedding(head_dim)

        q = torch.randn(batch_size, seq_len, num_heads, head_dim)
        k = torch.randn(batch_size, seq_len, num_heads, head_dim)

        q_rot, k_rot = rope(q, k)

        # Check output shapes
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

        # Check that rotation preserves norms (approximately)
        q_norm = torch.norm(q, dim=-1)
        q_rot_norm = torch.norm(q_rot, dim=-1)
        assert torch.allclose(q_norm, q_rot_norm, atol=1e-5)

    def test_caching(self):
        """Test that RoPE properly caches rotation matrices."""
        rope = RotaryPositionalEmbedding(64, max_seq_len=128)

        # First call should compute and cache
        q1 = torch.randn(1, 64, 1, 64)
        k1 = torch.randn(1, 64, 1, 64)
        rope(q1, k1)

        assert rope.cached_seq_len == 64
        assert rope.cos_cached is not None
        assert rope.sin_cached is not None

        # Second call with same sequence length should use cache
        q2 = torch.randn(1, 64, 1, 64)
        k2 = torch.randn(1, 64, 1, 64)
        rope(q2, k2)  # Should use cached values


class TestMultiHeadAttention:
    """Test MultiHeadAttention implementation."""

    def test_initialization(self):
        """Test MHA initialization."""
        d_model, num_heads = 768, 12
        mha = MultiHeadAttention(d_model, num_heads)

        assert mha.d_model == d_model
        assert mha.num_heads == num_heads
        assert mha.head_dim == d_model // num_heads

    def test_forward_pass(self):
        """Test MHA forward pass."""
        batch_size, seq_len, d_model = 2, 10, 768
        num_heads = 12

        mha = MultiHeadAttention(d_model, num_heads)
        x = torch.randn(batch_size, seq_len, d_model)

        output = mha(x)

        assert output.shape == x.shape

    def test_grouped_query_attention(self):
        """Test Grouped Query Attention."""
        d_model, num_heads, num_kv_heads = 768, 12, 4

        mha = MultiHeadAttention(d_model, num_heads, num_kv_heads=num_kv_heads)

        assert mha.num_kv_heads == num_kv_heads
        assert mha.num_kv_groups == num_heads // num_kv_heads

        x = torch.randn(2, 10, d_model)
        output = mha(x)

        assert output.shape == x.shape

    def test_causal_masking(self):
        """Test causal masking in MHA."""
        d_model, num_heads = 512, 8
        seq_len = 10

        mha = MultiHeadAttention(d_model, num_heads)
        x = torch.randn(1, seq_len, d_model)

        output = mha(x, causal_mask=True)
        assert output.shape == x.shape


class TestFeedForward:
    """Test FeedForward implementation."""

    def test_initialization(self):
        """Test FFN initialization."""
        d_model, d_ff = 768, 3072
        ffn = FeedForward(d_model, d_ff)

        assert ffn.d_model == d_model
        assert ffn.d_ff == d_ff

    def test_forward_pass(self):
        """Test FFN forward pass."""
        batch_size, seq_len, d_model = 2, 10, 768
        ffn = FeedForward(d_model)

        x = torch.randn(batch_size, seq_len, d_model)
        output = ffn(x)

        assert output.shape == x.shape

    def test_swiglu_activation(self):
        """Test SwiGLU activation."""
        d_model = 768
        ffn = FeedForward(d_model, activation="swiglu")

        x = torch.randn(2, 10, d_model)
        output = ffn(x)

        assert output.shape == x.shape
        # SwiGLU should have w1, w2, and w3 layers
        assert hasattr(ffn, "w3")

    def test_different_activations(self):
        """Test different activation functions."""
        d_model = 512
        activations = ["relu", "gelu", "swish", "swiglu"]

        for activation in activations:
            ffn = FeedForward(d_model, activation=activation)
            x = torch.randn(1, 5, d_model)
            output = ffn(x)

            assert output.shape == x.shape


class TestTransformerBlock:
    """Test TransformerBlock implementation."""

    def test_initialization(self):
        """Test Transformer block initialization."""
        d_model, num_heads = 768, 12
        block = TransformerBlock(d_model, num_heads)

        assert isinstance(block.self_attn, MultiHeadAttention)
        assert isinstance(block.feed_forward, FeedForward)
        assert isinstance(block.norm1, RMSNorm)
        assert isinstance(block.norm2, RMSNorm)

    def test_forward_pass(self):
        """Test Transformer block forward pass."""
        batch_size, seq_len, d_model = 2, 10, 768
        block = TransformerBlock(d_model, 12)

        x = torch.randn(batch_size, seq_len, d_model)
        output = block(x)

        assert output.shape == x.shape

    def test_prenorm_vs_postnorm(self):
        """Test pre-norm vs post-norm configurations."""
        d_model, num_heads = 512, 8

        prenorm_block = TransformerBlock(d_model, num_heads, norm_first=True)
        postnorm_block = TransformerBlock(d_model, num_heads, norm_first=False)

        x = torch.randn(1, 5, d_model)

        prenorm_output = prenorm_block(x)
        postnorm_output = postnorm_block(x)

        assert prenorm_output.shape == x.shape
        assert postnorm_output.shape == x.shape
        # Outputs should be different due to different normalization order
        assert not torch.allclose(prenorm_output, postnorm_output)


class TestUtilityFunctions:
    """Test utility functions."""

    def test_create_transformer_stack(self):
        """Test transformer stack creation."""
        num_layers, d_model, num_heads = 6, 512, 8

        stack = create_transformer_stack(num_layers, d_model, num_heads)

        assert len(stack) == num_layers
        assert all(isinstance(layer, TransformerBlock) for layer in stack)

    def test_count_parameters(self):
        """Test parameter counting."""
        model = nn.Sequential(nn.Linear(100, 50), nn.Linear(50, 10))

        param_count = count_parameters(model)

        # Linear layers: (100*50 + 50) + (50*10 + 10) = 5050 + 510 = 5560
        expected = (100 * 50 + 50) + (50 * 10 + 10)
        assert param_count == expected

    def test_initialize_weights(self):
        """Test weight initialization."""
        model = nn.Sequential(nn.Linear(100, 50), RMSNorm(50), nn.Linear(50, 10))

        # Initialize with Xavier uniform
        initialize_weights(model, "xavier_uniform")

        # Check that weights are initialized (not zeros)
        for module in model.modules():
            if isinstance(module, nn.Linear):
                assert not torch.allclose(module.weight, torch.zeros_like(module.weight))


class TestBackwardCompatibility:
    """Test backward compatibility with legacy components."""

    def test_import_from_components(self):
        """Test that components can be imported from legacy module."""
        from src.models.components import FeedForward, MultiHeadAttention, RMSNorm, TransformerBlock

        # Should be able to create instances
        norm = RMSNorm(512)
        attn = MultiHeadAttention(512, 8)
        ffn = FeedForward(512)
        block = TransformerBlock(512, 8)

        # Should work with sample input
        x = torch.randn(1, 5, 512)

        norm_out = norm(x)
        attn_out = attn(x)
        ffn_out = ffn(x)
        block_out = block(x)

        assert all(out.shape == x.shape for out in [norm_out, attn_out, ffn_out, block_out])

    def test_legacy_aliases(self):
        """Test that legacy aliases work."""
        from src.models.components import (
            LegacyFeedForward,
            LegacyMultiHeadAttention,
            LegacyRMSNorm,
            LegacyTransformerBlock,
        )

        # Should be the same as the main classes
        assert LegacyRMSNorm is RMSNorm
        assert LegacyMultiHeadAttention is MultiHeadAttention
        assert LegacyFeedForward is FeedForward
        assert LegacyTransformerBlock is TransformerBlock


if __name__ == "__main__":
    pytest.main([__file__])
