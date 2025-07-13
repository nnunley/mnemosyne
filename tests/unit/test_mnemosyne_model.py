"""
Unit tests for Mnemosyne model architecture.

Tests cover:
- Model initialization and configuration
- Forward pass functionality
- Memory integration
- Diffusion capabilities
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.mnemosyne_model import (
    MnemosyneAttention,
    MnemosyneBlock,
    MnemosyneConfig,
    MnemosyneModel,
    MnemosyneWithDiffusion,
    RotaryPositionalEmbedding,
    TimestepEmbedding,
    get_mnemosyne_base,
    get_mnemosyne_large,
    get_mnemosyne_small,
)
from src.models.mnemosyne_memory_integrated import IntegratedTitansConfig


class TestMnemosyneConfig:
    """Test configuration dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = MnemosyneConfig()

        assert config.vocab_size == 50257
        assert config.d_model == 768
        assert config.n_heads == 12
        assert config.n_layers == 12
        assert config.use_memory is False
        assert config.use_parallel_generation is False

    def test_config_with_memory(self):
        """Test configuration with memory enabled."""
        config = MnemosyneConfig(use_memory=True)

        assert config.use_memory is True
        assert config.memory_config is not None
        assert isinstance(config.memory_config, IntegratedTitansConfig)
        assert config.memory_layers == [2, 5, 8, 11]  # Every 3rd layer

    def test_custom_memory_layers(self):
        """Test custom memory layer specification."""
        config = MnemosyneConfig(use_memory=True, memory_layers=[0, 6, 11])

        assert config.memory_layers == [0, 6, 11]

    def test_preset_configs(self):
        """Test preset configurations."""
        small = get_mnemosyne_small()
        base = get_mnemosyne_base()
        large = get_mnemosyne_large()

        assert small.d_model == 512
        assert base.d_model == 768
        assert large.d_model == 1024

        assert small.n_layers == 6
        assert base.n_layers == 12
        assert large.n_layers == 24


class TestRotaryPositionalEmbedding:
    """Test rotary positional embeddings."""

    def test_initialization(self):
        """Test RoPE initialization."""
        rope = RotaryPositionalEmbedding(dim=64, max_seq_len=512)

        assert rope.dim == 64
        assert rope.max_seq_len == 512
        assert rope.cos_cached.shape == (512, 64)
        assert rope.sin_cached.shape == (512, 64)

    def test_forward_pass(self):
        """Test RoPE forward pass."""
        batch_size, seq_len, n_heads, d_head = 2, 128, 8, 64
        rope = RotaryPositionalEmbedding(dim=d_head, max_seq_len=512)

        x = torch.randn(batch_size, seq_len, n_heads, d_head)
        x_rot = rope(x, seq_len)

        assert x_rot.shape == x.shape
        assert not torch.allclose(x_rot, x)  # Should be different

    @pytest.mark.parametrize("seq_len", [64, 128, 256])
    def test_different_sequence_lengths(self, seq_len):
        """Test RoPE with different sequence lengths."""
        rope = RotaryPositionalEmbedding(dim=64, max_seq_len=512)
        x = torch.randn(1, seq_len, 8, 64)

        x_rot = rope(x, seq_len)
        assert x_rot.shape == x.shape


class TestMnemosyneAttention:
    """Test multi-head attention module."""

    @pytest.fixture
    def attention_module(self):
        """Create attention module for testing."""
        config = MnemosyneConfig(d_model=256, n_heads=8)
        return MnemosyneAttention(config)

    def test_initialization(self, attention_module):
        """Test attention initialization."""
        assert attention_module.n_heads == 8
        assert attention_module.d_head == 32

    def test_forward_pass(self, attention_module):
        """Test attention forward pass."""
        batch_size, seq_len = 2, 64
        x = torch.randn(batch_size, seq_len, 256)

        output, cache = attention_module(x, use_cache=False)

        assert output.shape == (batch_size, seq_len, 256)
        assert cache is None

    def test_with_cache(self, attention_module):
        """Test attention with key-value caching."""
        batch_size, seq_len = 2, 64
        x = torch.randn(batch_size, seq_len, 256)

        output, cache = attention_module(x, use_cache=True)

        assert output.shape == (batch_size, seq_len, 256)
        assert cache is not None
        assert len(cache) == 2  # keys and values
        assert cache[0].shape == (batch_size, 8, seq_len, 32)  # keys
        assert cache[1].shape == (batch_size, 8, seq_len, 32)  # values

    def test_with_attention_mask(self, attention_module):
        """Test attention with masking."""
        batch_size, seq_len = 2, 64
        x = torch.randn(batch_size, seq_len, 256)

        # Create causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask.masked_fill(mask == 1, -1e9)
        mask = mask.unsqueeze(0).unsqueeze(0)

        output, _ = attention_module(x, attention_mask=mask)
        assert output.shape == (batch_size, seq_len, 256)


class TestMnemosyneBlock:
    """Test transformer block."""

    @pytest.fixture
    def block(self):
        """Create transformer block for testing."""
        config = MnemosyneConfig(d_model=256, n_heads=8, d_ff=1024)
        return MnemosyneBlock(config)

    def test_forward_pass(self, block):
        """Test block forward pass."""
        batch_size, seq_len = 2, 64
        x = torch.randn(batch_size, seq_len, 256)

        output, cache = block(x)

        assert output.shape == x.shape
        assert not torch.allclose(output, x)  # Should be transformed

    def test_residual_connections(self, block):
        """Test that residual connections are working."""
        x = torch.randn(2, 64, 256)

        # Set dropout to 0 for deterministic test
        for module in block.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0

        output, _ = block(x)

        # With residual connections, output should not be too different from input
        diff = (output - x).abs().mean()
        assert diff < 10.0  # Reasonable threshold


class TestTimestepEmbedding:
    """Test timestep embedding module."""

    def test_initialization(self):
        """Test timestep embedding initialization."""
        t_emb = TimestepEmbedding(d_model=256, max_timesteps=1000)

        assert t_emb.d_model == 256
        assert t_emb.max_timesteps == 1000

    def test_forward_pass(self):
        """Test timestep embedding forward pass."""
        t_emb = TimestepEmbedding(d_model=256, max_timesteps=1000)

        batch_size = 4
        timesteps = torch.randint(0, 1000, (batch_size,))

        embeddings = t_emb(timesteps)

        assert embeddings.shape == (batch_size, 256)
        assert not torch.allclose(embeddings[0], embeddings[1])  # Different timesteps

    def test_sinusoidal_properties(self):
        """Test that embeddings have sinusoidal properties."""
        t_emb = TimestepEmbedding(d_model=256, max_timesteps=1000)

        # Same timestep should give same embedding
        t1 = torch.tensor([100, 100])
        emb1 = t_emb(t1)
        assert torch.allclose(emb1[0], emb1[1])


class TestMnemosyneModel:
    """Test main Mnemosyne model."""

    @pytest.fixture
    def model(self):
        """Create model for testing."""
        config = MnemosyneConfig(vocab_size=1000, d_model=128, n_heads=4, n_layers=2, d_ff=256)
        return MnemosyneModel(config)

    def test_initialization(self, model):
        """Test model initialization."""
        assert model.config.vocab_size == 1000
        assert len(model.blocks) == 2

        # Check parameter tying
        assert model.token_embedding.weight is model.lm_head.weight

    def test_forward_pass(self, model):
        """Test model forward pass."""
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))

        outputs = model(input_ids)

        assert "logits" in outputs
        assert outputs["logits"].shape == (batch_size, seq_len, 1000)

    def test_forward_with_timesteps(self, model):
        """Test model forward pass with diffusion timesteps."""
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))

        outputs = model(input_ids, timesteps=timesteps)

        assert "logits" in outputs
        assert outputs["logits"].shape == (batch_size, seq_len, 1000)

    def test_forward_with_cache(self, model):
        """Test model forward pass with caching."""
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))

        outputs = model(input_ids, use_cache=True)

        assert "past_key_values" in outputs
        assert len(outputs["past_key_values"]) == 2  # 2 layers

    def test_generate_autoregressive(self, model):
        """Test autoregressive generation."""
        input_ids = torch.randint(0, 1000, (1, 10))

        output = model.generate(
            input_ids=input_ids, max_length=20, temperature=1.0, do_sample=False
        )

        assert output.shape == (1, 20)
        assert output[:, :10].equal(input_ids)  # Prompt preserved

    @pytest.mark.parametrize("top_k,top_p", [(10, None), (None, 0.9), (50, 0.95)])
    def test_generate_with_sampling(self, model, top_k, top_p):
        """Test generation with different sampling strategies."""
        input_ids = torch.randint(0, 1000, (1, 10))

        output = model.generate(
            input_ids=input_ids,
            max_length=30,
            temperature=0.8,
            top_k=top_k,
            top_p=top_p,
            do_sample=True,
        )

        assert output.shape[1] <= 30
        assert output.shape[1] >= 10


class TestMnemosyneWithDiffusion:
    """Test model with diffusion wrapper."""

    @pytest.fixture
    def model(self):
        """Create model with diffusion for testing."""
        config = get_mnemosyne_small()
        config.vocab_size = 1000  # Smaller for testing
        config.diffusion_config.vocab_size = 1000  # Make sure diffusion config matches
        return MnemosyneWithDiffusion(config)

    def test_initialization(self, model):
        """Test model initialization."""
        assert hasattr(model, "model")
        assert hasattr(model, "diffusion")
        assert model.config.diffusion_config is not None

    def test_forward_with_diffusion(self, model):
        """Test forward pass with diffusion training."""
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))

        outputs = model(input_ids=input_ids, timesteps=timesteps, labels=input_ids)

        assert "loss" in outputs
        assert "logits" in outputs
        assert outputs["loss"].item() > 0

    def test_forward_without_diffusion(self, model):
        """Test forward pass without diffusion (standard LM)."""
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))

        outputs = model(input_ids=input_ids, labels=input_ids)

        assert "loss" in outputs
        assert outputs["loss"].item() > 0

    def test_diffusion_sampling(self, model):
        """Test diffusion-based sampling."""
        samples = model.sample(num_samples=2, seq_length=32, temperature=1.0)

        assert samples.shape == (2, 32)
        assert (samples >= 0).all()
        assert (samples < 1000).all()

    def test_loss_computation(self, model):
        """Test that losses are computed correctly."""
        batch_size, seq_len = 4, 64
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))

        # Diffusion loss
        outputs_diff = model(input_ids=input_ids, timesteps=timesteps, labels=input_ids)

        # Standard LM loss
        outputs_lm = model(input_ids=input_ids, labels=input_ids)

        # Losses should be different
        assert not torch.allclose(outputs_diff["loss"], outputs_lm["loss"])


class TestMemoryIntegration:
    """Test memory integration with Mnemosyne model."""

    @pytest.fixture
    def model_with_memory(self):
        """Create model with memory enabled."""
        config = MnemosyneConfig(
            vocab_size=1000,
            d_model=128,
            n_heads=4,
            n_layers=3,
            use_memory=True,
            memory_layers=[1],  # Add memory to layer 1
        )
        # Note: Full memory integration would require updating MnemosyneModel
        # This is a placeholder for when memory is fully integrated
        return MnemosyneModel(config)

    def test_memory_config(self, model_with_memory):
        """Test that memory configuration is set up correctly."""
        config = model_with_memory.config
        assert config.use_memory is True
        assert config.memory_config is not None
        assert config.memory_layers == [1]

    # Additional memory tests would go here once integration is complete


class TestModelParameterCounts:
    """Test parameter counting for different model sizes."""

    def test_small_model_parameters(self):
        """Test parameter count for small model."""
        config = get_mnemosyne_small()
        model = MnemosyneModel(config)

        param_count = sum(p.numel() for p in model.parameters())
        # Updated estimate: ~47M parameters (includes full vocabulary)
        assert 40_000_000 < param_count < 50_000_000

    def test_base_model_parameters(self):
        """Test parameter count for base model."""
        config = get_mnemosyne_base()
        model = MnemosyneModel(config)

        param_count = sum(p.numel() for p in model.parameters())
        # Updated estimate: ~128M parameters (includes full vocabulary)
        assert 120_000_000 < param_count < 135_000_000

    def test_trainable_parameters(self):
        """Test that all parameters are trainable by default."""
        config = get_mnemosyne_small()
        model = MnemosyneModel(config)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert total_params == trainable_params


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
