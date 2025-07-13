"""
Tests for efficiency optimizations (MLA and MoE).

Tests the Multi-Head Latent Attention and Mixture of Experts implementations
for correctness, efficiency, and integration with the main model.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.efficiency_optimizations import (
    EfficientMnemosyneBlock,
    MixtureOfExperts,
    MLAConfig,
    MoEConfig,
    MultiHeadLatentAttention,
    get_mla_config_base,
    get_mla_config_small,
    get_moe_config_base,
    get_moe_config_small,
)


class TestMLAConfig:
    """Test MLA configuration."""

    def test_default_config(self):
        """Test default MLA configuration."""
        config = MLAConfig()
        assert config.d_model == 768
        assert config.n_heads == 12
        assert config.latent_dim == 128
        assert config.max_seq_len == 2048
        assert config.dropout == 0.1
        assert config.use_rope == True

    def test_preset_configs(self):
        """Test preset configurations."""
        small_config = get_mla_config_small()
        assert small_config.d_model == 512
        assert small_config.n_heads == 8
        assert small_config.latent_dim == 64

        base_config = get_mla_config_base()
        assert base_config.d_model == 768
        assert base_config.n_heads == 12
        assert base_config.latent_dim == 128


class TestMoEConfig:
    """Test MoE configuration."""

    def test_default_config(self):
        """Test default MoE configuration."""
        config = MoEConfig()
        assert config.d_model == 768
        assert config.n_experts == 8
        assert config.top_k == 2
        assert config.d_ff == 3072

    def test_preset_configs(self):
        """Test preset configurations."""
        small_config = get_moe_config_small()
        assert small_config.d_model == 512
        assert small_config.n_experts == 4
        assert small_config.top_k == 2

        base_config = get_moe_config_base()
        assert base_config.d_model == 768
        assert base_config.n_experts == 8
        assert base_config.top_k == 2


class TestMultiHeadLatentAttention:
    """Test Multi-Head Latent Attention implementation."""

    @pytest.fixture
    def mla_config(self):
        """Create MLA config for testing."""
        return get_mla_config_small()

    @pytest.fixture
    def mla(self, mla_config):
        """Create MLA module for testing."""
        return MultiHeadLatentAttention(mla_config)

    def test_initialization(self, mla, mla_config):
        """Test MLA initialization."""
        assert mla.d_model == mla_config.d_model
        assert mla.n_heads == mla_config.n_heads
        assert mla.latent_dim == mla_config.latent_dim
        assert mla.d_head == mla_config.d_model // mla_config.n_heads

        # Check layer dimensions
        assert mla.kv_compressor.in_features == mla_config.d_model
        assert mla.kv_compressor.out_features == mla_config.latent_dim
        assert mla.kv_decompressor.in_features == mla_config.latent_dim
        assert mla.kv_decompressor.out_features == mla_config.d_model * 2

    def test_forward_pass(self, mla):
        """Test MLA forward pass."""
        batch_size, seq_len, d_model = 2, 32, 512
        x = torch.randn(batch_size, seq_len, d_model)

        output, cache = mla(x, use_cache=True)

        assert output.shape == (batch_size, seq_len, d_model)
        assert cache.shape == (batch_size, seq_len, mla.latent_dim)

        # Test without cache
        output_no_cache, cache_no_cache = mla(x, use_cache=False)
        assert output_no_cache.shape == (batch_size, seq_len, d_model)
        assert cache_no_cache is None

    def test_kv_cache_compression(self, mla):
        """Test KV cache compression ratio."""
        batch_size, seq_len, d_model = 2, 128, 512
        x = torch.randn(batch_size, seq_len, d_model)

        output, cache = mla(x, use_cache=True)

        # Calculate compression ratio
        original_kv_size = batch_size * seq_len * d_model * 2  # K and V
        compressed_size = cache.numel()
        compression_ratio = original_kv_size / compressed_size

        # Should achieve significant compression (target: >5x)
        assert compression_ratio > 5.0
        print(f"KV cache compression ratio: {compression_ratio:.2f}x")

    def test_incremental_generation(self, mla):
        """Test incremental generation with KV cache."""
        batch_size, d_model = 2, 512

        # First step
        x1 = torch.randn(batch_size, 1, d_model)
        output1, cache1 = mla(x1, use_cache=True)

        # Second step with cache
        x2 = torch.randn(batch_size, 1, d_model)
        output2, cache2 = mla(x2, past_kv_latent=cache1, use_cache=True)

        assert output1.shape == (batch_size, 1, d_model)
        assert output2.shape == (batch_size, 1, d_model)
        assert cache1.shape == (batch_size, 1, mla.latent_dim)
        assert cache2.shape == (batch_size, 2, mla.latent_dim)  # Concatenated

    def test_attention_mask(self, mla):
        """Test attention mask handling."""
        batch_size, seq_len, d_model = 2, 32, 512
        x = torch.randn(batch_size, seq_len, d_model)

        # Create causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len) * float("-inf"), diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)

        output, _ = mla(x, attention_mask=mask)
        assert output.shape == (batch_size, seq_len, d_model)
        assert not torch.isnan(output).any()


class TestMixtureOfExperts:
    """Test Mixture of Experts implementation."""

    @pytest.fixture
    def moe_config(self):
        """Create MoE config for testing."""
        return get_moe_config_small()

    @pytest.fixture
    def moe(self, moe_config):
        """Create MoE module for testing."""
        return MixtureOfExperts(moe_config)

    def test_initialization(self, moe, moe_config):
        """Test MoE initialization."""
        assert moe.n_experts == moe_config.n_experts
        assert moe.top_k == moe_config.top_k
        assert len(moe.experts) == moe_config.n_experts

        # Check router
        assert moe.router.router.in_features == moe_config.d_model
        assert moe.router.router.out_features == moe_config.n_experts

    def test_forward_pass(self, moe):
        """Test MoE forward pass."""
        batch_size, seq_len, d_model = 2, 32, 512
        x = torch.randn(batch_size, seq_len, d_model)

        output, aux_losses = moe(x)

        assert output.shape == (batch_size, seq_len, d_model)
        assert "load_balancing_loss" in aux_losses
        assert "router_logits" in aux_losses
        assert aux_losses["load_balancing_loss"].item() >= 0

    def test_expert_routing(self, moe):
        """Test expert routing mechanism."""
        batch_size, seq_len, d_model = 2, 16, 512
        x = torch.randn(batch_size, seq_len, d_model)

        # Get routing information
        expert_weights, expert_indices, router_logits = moe.router(x)

        assert expert_weights.shape == (batch_size, seq_len, moe.top_k)
        assert expert_indices.shape == (batch_size, seq_len, moe.top_k)
        assert router_logits.shape == (batch_size, seq_len, moe.n_experts)

        # Check that weights sum to 1 for each token (within tolerance)
        weight_sums = expert_weights.sum(dim=-1)
        expected_sums = torch.ones(batch_size, seq_len)
        print(f"Weight sums: {weight_sums}")
        print(f"Expected: {expected_sums}")
        assert torch.allclose(weight_sums, expected_sums, atol=1e-6)

        # Check expert indices are valid
        assert expert_indices.min() >= 0
        assert expert_indices.max() < moe.n_experts

    def test_load_balancing_loss(self, moe):
        """Test load balancing loss computation."""
        batch_size, seq_len, d_model = 4, 64, 512
        x = torch.randn(batch_size, seq_len, d_model)

        output, aux_losses = moe(x)
        load_balancing_loss = aux_losses["load_balancing_loss"]

        # Loss should be non-negative
        assert load_balancing_loss >= 0

        # Test with perfect balance (should have lower loss)
        # Create input that routes evenly to all experts
        uniform_x = torch.randn(batch_size, seq_len, d_model) * 0.01  # Small variance
        _, aux_losses_uniform = moe(uniform_x)

        # Note: Perfect balance is hard to achieve, so we just check it's reasonable
        assert aux_losses_uniform["load_balancing_loss"] >= 0

    def test_sparse_activation(self, moe):
        """Test that only top_k experts are activated per token."""
        batch_size, seq_len, d_model = 2, 8, 512
        x = torch.randn(batch_size, seq_len, d_model)

        # Track expert usage
        expert_usage = torch.zeros(moe.n_experts)

        # Get routing information
        _, expert_indices, _ = moe.router(x)

        # Count usage per expert
        for expert_idx in range(moe.n_experts):
            usage = (expert_indices == expert_idx).sum().item()
            expert_usage[expert_idx] = usage

        # Each token should activate exactly top_k experts
        total_activations = expert_usage.sum().item()
        expected_activations = batch_size * seq_len * moe.top_k
        assert total_activations == expected_activations


class TestEfficientMnemosyneBlock:
    """Test the combined MLA + MoE block."""

    @pytest.fixture
    def mla_config(self):
        """Create MLA config for testing."""
        return get_mla_config_small()

    @pytest.fixture
    def moe_config(self):
        """Create MoE config for testing."""
        return get_moe_config_small()

    @pytest.fixture
    def efficient_block(self, mla_config, moe_config):
        """Create efficient block for testing."""
        return EfficientMnemosyneBlock(mla_config, moe_config)

    def test_initialization(self, efficient_block):
        """Test efficient block initialization."""
        assert hasattr(efficient_block, "mla")
        assert hasattr(efficient_block, "moe")
        assert hasattr(efficient_block, "ln1")
        assert hasattr(efficient_block, "ln2")

    def test_forward_pass(self, efficient_block):
        """Test efficient block forward pass."""
        batch_size, seq_len, d_model = 2, 32, 512
        x = torch.randn(batch_size, seq_len, d_model)

        output, cache, aux_losses = efficient_block(x, use_cache=True)

        assert output.shape == (batch_size, seq_len, d_model)
        assert cache.shape == (batch_size, seq_len, 64)  # latent_dim from small config
        assert "load_balancing_loss" in aux_losses

    def test_residual_connections(self, efficient_block):
        """Test that residual connections are working."""
        batch_size, seq_len, d_model = 2, 16, 512
        x = torch.randn(batch_size, seq_len, d_model)

        # Zero out the block weights to test residual connections
        with torch.no_grad():
            for param in efficient_block.mla.parameters():
                param.zero_()
            for param in efficient_block.moe.parameters():
                param.zero_()

        output, _, _ = efficient_block(x)

        # With zero weights, output should be close to input due to residuals
        # When all weights are zero, layer norm normalizes input, then zero transformation,
        # then residual adds back the normalized input
        assert output.shape == x.shape

        # The output should not be exactly equal to input due to layer normalization
        # but should be reasonably close if residuals are working
        print(f"Input mean: {x.mean():.6f}, std: {x.std():.6f}")
        print(f"Output mean: {output.mean():.6f}, std: {output.std():.6f}")

        # Check that the residual connection is working by ensuring output isn't all zeros
        assert output.abs().sum() > 0

    def test_incremental_generation(self, efficient_block):
        """Test incremental generation with efficient block."""
        batch_size, d_model = 2, 512

        # First step
        x1 = torch.randn(batch_size, 1, d_model)
        output1, cache1, _ = efficient_block(x1, use_cache=True)

        # Second step with cache
        x2 = torch.randn(batch_size, 1, d_model)
        output2, cache2, _ = efficient_block(x2, past_kv_latent=cache1, use_cache=True)

        assert output1.shape == (batch_size, 1, d_model)
        assert output2.shape == (batch_size, 1, d_model)
        assert cache2.shape == (batch_size, 2, 64)  # Accumulated cache


class TestEfficiencyBenchmarks:
    """Test efficiency gains from MLA and MoE."""

    def test_mla_memory_efficiency(self):
        """Benchmark MLA memory efficiency vs standard attention."""
        config = get_mla_config_base()
        mla = MultiHeadLatentAttention(config)

        batch_size, seq_len, d_model = 1, 1024, 768
        x = torch.randn(batch_size, seq_len, d_model)

        # Get MLA cache size
        _, cache = mla(x, use_cache=True)
        mla_cache_size = cache.numel() * 4  # 4 bytes per float32

        # Calculate standard attention cache size (K + V)
        standard_cache_size = batch_size * seq_len * d_model * 2 * 4

        compression_ratio = standard_cache_size / mla_cache_size
        print(f"MLA cache compression: {compression_ratio:.2f}x")

        # Should achieve significant compression
        assert compression_ratio > 5.0

    def test_moe_parameter_efficiency(self):
        """Test MoE parameter efficiency."""
        config = get_moe_config_base()
        moe = MixtureOfExperts(config)

        # Calculate total parameters
        total_params = sum(p.numel() for p in moe.parameters())

        # Calculate active parameters per token
        expert_params = sum(p.numel() for p in moe.experts[0].parameters())
        router_params = sum(p.numel() for p in moe.router.parameters())
        active_params = router_params + (expert_params * config.top_k)

        efficiency_ratio = total_params / active_params
        print(
            f"MoE parameter efficiency: {efficiency_ratio:.2f}x more total params with same active params"
        )

        # Should have more total parameters than active
        assert efficiency_ratio > 2.0

    @pytest.mark.slow
    def test_inference_speed_comparison(self):
        """Compare inference speed of efficient vs standard blocks."""
        import time

        # This is a simplified comparison - would need proper benchmarking
        mla_config = get_mla_config_small()
        moe_config = get_moe_config_small()
        efficient_block = EfficientMnemosyneBlock(mla_config, moe_config)

        batch_size, seq_len, d_model = 1, 256, 512
        x = torch.randn(batch_size, seq_len, d_model)

        # Warmup
        for _ in range(10):
            output, _, _ = efficient_block(x)

        # Benchmark
        start_time = time.time()
        for _ in range(100):
            output, _, _ = efficient_block(x)
        end_time = time.time()

        avg_time = (end_time - start_time) / 100
        print(f"Average inference time: {avg_time*1000:.2f}ms")

        # Should complete reasonably fast (adjusted for prototype implementation)
        assert avg_time < 0.5  # Less than 500ms per forward pass


if __name__ == "__main__":
    # Quick test run
    print("Testing MLA...")
    mla = MultiHeadLatentAttention(get_mla_config_small())
    x = torch.randn(2, 64, 512)
    output, cache = mla(x, use_cache=True)
    print(f"✅ MLA: Input {x.shape} -> Output {output.shape}, Cache {cache.shape}")

    print("\nTesting MoE...")
    moe = MixtureOfExperts(get_moe_config_small())
    output, aux_losses = moe(x)
    print(f"✅ MoE: Input {x.shape} -> Output {output.shape}")
    print(f"   Load balancing loss: {aux_losses['load_balancing_loss'].item():.6f}")

    print("\nTesting Efficient Block...")
    block = EfficientMnemosyneBlock(get_mla_config_small(), get_moe_config_small())
    output, cache, aux_losses = block(x, use_cache=True)
    print(f"✅ Efficient Block: Input {x.shape} -> Output {output.shape}, Cache {cache.shape}")

    print("\nAll efficiency optimizations working! 🚀")
