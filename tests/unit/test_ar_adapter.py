"""
Unit tests for AR to Diffusion adapter.
"""

from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch.nn as nn

from src.models.ar_to_diffusion_adapter import (
    ARToDiffusionAdapter,
    AttentionMaskAnnealer,
    adapt_ar_model_to_diffusion,
)


class TestAttentionMaskAnnealer:
    """Test AttentionMaskAnnealer functionality."""

    def test_initialization(self):
        """Test AttentionMaskAnnealer initialization."""
        annealer = AttentionMaskAnnealer(anneal_steps=1000)

        assert annealer.anneal_steps == 1000
        assert annealer.current_step == 0

    def test_get_anneal_attn_mask(self):
        """Test attention mask generation."""
        annealer = AttentionMaskAnnealer(anneal_steps=1000)
        seq_len = 10
        batch_size = 2
        dtype = torch.float32
        device = torch.device("cpu")

        # Test with ratio=0 (fully causal)
        mask = annealer.get_anneal_attn_mask(
            seq_len, batch_size, dtype, device, attn_mask_ratio=0.0
        )
        assert mask.shape == (batch_size, 1, seq_len, seq_len)
        # Should have upper triangular part masked
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                assert mask[0, 0, i, j] == float("-inf")

        # Test with ratio=1 (fully bidirectional)
        mask = annealer.get_anneal_attn_mask(
            seq_len, batch_size, dtype, device, attn_mask_ratio=1.0
        )
        assert (mask == 0).all()  # No masking

        # Test automatic ratio based on current_step
        annealer.current_step = 500
        mask = annealer.get_anneal_attn_mask(seq_len, batch_size, dtype, device)
        # Should be partially masked
        mask_sum = (mask == float("-inf")).sum()
        assert mask_sum > 0  # Some masking
        assert mask_sum < batch_size * seq_len * (seq_len - 1) / 2  # Not fully causal

    def test_step_increment(self):
        """Test step increment behavior."""
        annealer = AttentionMaskAnnealer(anneal_steps=1000)
        assert annealer.current_step == 0

        annealer.step()
        assert annealer.current_step == 1

        annealer.step()
        assert annealer.current_step == 2


class MockARModel(nn.Module):
    """Mock AR model for testing."""

    def __init__(self, hidden_size=768, num_heads=12):
        super().__init__()
        self.config = Mock()
        self.config.hidden_size = hidden_size
        self.config.num_attention_heads = num_heads
        self.config.vocab_size = 50257

        self.embeddings = Mock()
        self.embeddings.word_embeddings = nn.Embedding(50257, hidden_size)

        self.transformer = Mock()
        self.lm_head = nn.Linear(hidden_size, 50257)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        batch_size, seq_len = input_ids.shape
        hidden_states = torch.randn(batch_size, seq_len, self.config.hidden_size)

        output = Mock()
        output.last_hidden_state = hidden_states
        return output

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings


class TestARToDiffusionAdapter:
    """Test ARToDiffusionAdapter functionality."""

    @pytest.fixture
    def mock_model(self):
        """Create mock AR model."""
        return MockARModel()

    @pytest.fixture
    def adapter(self, mock_model):
        """Create adapter instance."""
        return ARToDiffusionAdapter(
            base_model=mock_model,
            hidden_dim=768,
            num_heads=12,
            annealing_steps=1000,
            annealing_type="linear",
        )

    def test_initialization(self, adapter):
        """Test adapter initialization."""
        assert adapter.hidden_dim == 768
        assert adapter.num_heads == 12
        assert adapter.vocab_size == 50257
        assert adapter.training_step == 0

        assert isinstance(adapter.time_embedding, TimeEmbedding)
        assert isinstance(adapter.mask_annealer, AttentionMaskAnnealer)

    def test_forward_training_mode(self, adapter):
        """Test forward pass in training mode."""
        adapter.train()
        batch_size, seq_len = 2, 16

        input_ids = torch.randint(0, 50257, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))

        output = adapter(input_ids, timesteps)

        assert output.shape == (batch_size, seq_len, 50257)
        assert adapter.training_step == 1

    def test_forward_eval_mode(self, adapter):
        """Test forward pass in eval mode."""
        adapter.eval()
        batch_size, seq_len = 2, 16

        input_ids = torch.randint(0, 50257, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))

        output = adapter(input_ids, timesteps)

        assert output.shape == (batch_size, seq_len, 50257)
        assert adapter.training_step == 0  # Not incremented in eval

    def test_forward_with_attention_mask(self, adapter):
        """Test forward pass with attention mask."""
        batch_size, seq_len = 2, 16

        input_ids = torch.randint(0, 50257, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))
        attention_mask = torch.ones(batch_size, seq_len)
        attention_mask[0, 10:] = 0  # Mask out last tokens

        output = adapter(input_ids, timesteps, attention_mask=attention_mask)

        assert output.shape == (batch_size, seq_len, 50257)

    def test_forward_time_conditioning(self, adapter):
        """Test that time conditioning affects output."""
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, 50257, (batch_size, seq_len))

        # Same input, different timesteps
        timesteps1 = torch.zeros(batch_size)
        timesteps2 = torch.ones(batch_size) * 999

        adapter.eval()  # Consistent behavior
        output1 = adapter(input_ids, timesteps1)
        output2 = adapter(input_ids, timesteps2)

        # Outputs should be different due to time conditioning
        assert not torch.allclose(output1, output2)

    def test_get_input_embeddings(self, adapter, mock_model):
        """Test getting input embeddings."""
        embeddings = adapter.get_input_embeddings()
        assert embeddings == mock_model.embeddings.word_embeddings

    def test_forward_with_memory_augmentation(self, adapter):
        """Test forward pass with optional memory augmentation."""
        batch_size, seq_len = 2, 16

        input_ids = torch.randint(0, 50257, (batch_size, seq_len))
        timesteps = torch.randint(0, 1000, (batch_size,))
        memory_output = torch.randn(batch_size, seq_len, 768)

        # Should work with additional kwargs
        output = adapter(input_ids, timesteps, memory_output=memory_output)
        assert output.shape == (batch_size, seq_len, 50257)


class TestFactoryFunction:
    """Test create_adapter factory function."""

    @patch("src.models.ar_to_diffusion_adapter.AutoModel")
    def test_create_adapter_from_pretrained(self, mock_auto_model):
        """Test creating adapter from pretrained model."""
        # Setup mock
        mock_model = MockARModel()
        mock_auto_model.from_pretrained.return_value = mock_model

        adapter = create_adapter(
            model_name_or_path="bert-base-uncased", annealing_steps=2000, annealing_type="cosine"
        )

        assert isinstance(adapter, ARToDiffusionAdapter)
        assert adapter.annealing_steps == 2000
        assert adapter.mask_annealer.annealing_type == "cosine"

        mock_auto_model.from_pretrained.assert_called_once_with("bert-base-uncased")

    def test_create_adapter_from_model(self):
        """Test creating adapter from existing model."""
        mock_model = MockARModel(hidden_size=512, num_heads=8)

        adapter = create_adapter(model_name_or_path=mock_model, annealing_steps=1500)

        assert isinstance(adapter, ARToDiffusionAdapter)
        assert adapter.hidden_dim == 512
        assert adapter.num_heads == 8
        assert adapter.annealing_steps == 1500


class TestIntegrationScenarios:
    """Test integration scenarios for AR adapter."""

    def test_adapter_with_different_model_sizes(self):
        """Test adapter works with different model configurations."""
        # Small model
        small_model = MockARModel(hidden_size=256, num_heads=4)
        small_adapter = ARToDiffusionAdapter(small_model)
        assert small_adapter.hidden_dim == 256

        # Large model
        large_model = MockARModel(hidden_size=1024, num_heads=16)
        large_adapter = ARToDiffusionAdapter(large_model)
        assert large_adapter.hidden_dim == 1024

    def test_gradient_flow(self):
        """Test gradients flow through adapter."""
        model = MockARModel()
        adapter = ARToDiffusionAdapter(model)

        input_ids = torch.randint(0, 50257, (2, 16))
        timesteps = torch.randint(0, 1000, (2,))

        output = adapter(input_ids, timesteps)
        loss = output.mean()
        loss.backward()

        # Check time embedding has gradients
        assert adapter.time_embedding.time_embed.weight.grad is not None
        assert adapter.time_projection.weight.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
