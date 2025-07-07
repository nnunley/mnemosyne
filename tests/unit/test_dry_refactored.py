"""
Example of DRY refactored tests using shared fixtures and utilities.
This demonstrates the improvements made to eliminate code duplication.
"""

from src.config import ModelConfig
from src.models.mercury import MercuryModel


class TestDRYRefactoredExamples:
    """Examples showing how DRY refactoring eliminates code duplication."""

    def test_model_creation_with_config(self, model_config):
        """Test model creation using shared config fixture."""
        # Before DRY: Had to repeat parameter setup in every test
        # After DRY: Use shared fixture
        model = MercuryModel(config=model_config)

        assert model.vocab_size == model_config.vocab_size
        assert model.d_model == model_config.d_model

    def test_model_forward_pass(
        self, mercury_model, sample_tokens, sample_timesteps, assert_tensor
    ):
        """Test forward pass using shared fixtures and assertions."""
        # Before DRY: Had to create model, tokens, timesteps in every test
        # After DRY: Use shared fixtures and assertion utilities

        output = mercury_model(sample_tokens, sample_timesteps)

        # Use shared assertion utilities instead of repeating checks
        expected_shape = (
            sample_tokens.shape[0],
            sample_tokens.shape[1],
            mercury_model.vocab_size,
        )
        assert_tensor.assert_tensor_shape(output, expected_shape)

    def test_training_step(self, mercury_model, sample_tokens, assert_tensor):
        """Test training step with shared utilities."""
        # Before DRY: Repeated loss validation in every test
        # After DRY: Use shared assertion utilities

        loss = mercury_model.training_step(sample_tokens)
        assert_tensor.assert_valid_loss(loss)

    def test_sample_generation(self, mercury_model, model_config, assert_tensor):
        """Test sample generation with config-driven parameters."""
        # Before DRY: Hardcoded parameters in every generation test
        # After DRY: Use config for consistent parameters

        samples = mercury_model.sample(
            batch_size=2, seq_len=32, num_steps=5  # Reduced for testing
        )

        assert_tensor.assert_valid_tokens(samples, model_config.vocab_size)

    def test_config_validation(self):
        """Test configuration validation."""
        # Before DRY: Repeated validation logic
        # After DRY: Centralized validation in config class

        config = ModelConfig(d_model=63, num_heads=8)  # Invalid: not divisible

        try:
            config.validate()
            assert False, "Should have raised validation error"
        except ValueError as e:
            assert "divisible" in str(e)

    def test_multiple_model_configs(self):
        """Test different model configurations."""
        # Before DRY: Repeated config creation with different parameters
        # After DRY: Use config methods for variations

        # Standard config
        standard_config = ModelConfig()
        standard_model = MercuryModel(config=standard_config)

        # Small config for testing
        small_config = standard_config.small_config()
        small_model = MercuryModel(config=small_config)

        # Verify different sizes
        assert small_model.d_model < standard_model.d_model
        assert small_model.num_layers < standard_model.num_layers

    def test_device_compatibility(self, mercury_model):
        """Test device management utilities."""
        # Before DRY: Repeated device movement logic
        # After DRY: Use shared device utilities

        from src.utils import move_to_device

        # Test CPU (always available)
        cpu_model = move_to_device(mercury_model, "cpu")
        assert next(cpu_model.parameters()).device.type == "cpu"

    def test_parameter_counting(self, mercury_model):
        """Test model utilities."""
        # Before DRY: Repeated parameter counting logic
        # After DRY: Use shared model utilities

        from src.utils import ModelUtils

        param_count = ModelUtils.count_parameters(mercury_model)
        model_size_mb = ModelUtils.get_model_size_mb(mercury_model)

        assert param_count > 0
        assert model_size_mb > 0

    def test_backward_compatibility(self):
        """Test that old-style initialization still works."""
        # Ensure backward compatibility with individual parameters
        model = MercuryModel(vocab_size=1000, d_model=64, num_layers=2, timesteps=10)

        assert model.vocab_size == 1000
        assert model.d_model == 64
        assert model.num_layers == 2
        assert model.timesteps == 10
