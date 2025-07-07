import torch

from src.config import ModelConfig
from src.models.mercury import MercuryModel


class TestMercuryModel:
    """Test cases for Mercury main diffusion model class."""

    def test_init_with_defaults(self):
        """Test that MercuryModel initializes with reasonable defaults."""
        model = MercuryModel()
        # DRY: Use config defaults for consistency
        default_config = ModelConfig()
        assert model.vocab_size == default_config.vocab_size
        assert model.timesteps == default_config.timesteps
        assert model.schedule_type == default_config.schedule_type

    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        # DRY: Use configuration object instead of individual parameters
        config = ModelConfig(
            vocab_size=16000,
            timesteps=500,
            schedule_type="linear",
            model_dim=256,
            num_layers=4,
        )
        model = MercuryModel(config=config)
        assert model.vocab_size == config.vocab_size
        assert model.timesteps == config.timesteps
        assert model.schedule_type == config.schedule_type

    def test_has_required_components(self):
        """Test that model has all required components."""
        model = MercuryModel()

        # Should have noise schedule
        assert hasattr(model, "noise_schedule")

        # Should have transformer
        assert hasattr(model, "transformer")

    def test_forward_pass_shape(self):
        """Test that forward pass returns correct shape."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2)

        # Create test input: batch_size=2, seq_len=10
        input_ids = torch.randint(0, 100, (2, 10))
        timesteps = torch.randint(0, 1000, (2,))

        # Forward pass for training (denoising)
        output = model(input_ids, timesteps)

        # Output should be logits of shape (batch_size, seq_len, vocab_size)
        assert output.shape == (2, 10, 100)

    def test_training_step(self):
        """Test training step with denoising loss."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2, timesteps=10)

        # Clean text
        clean_text = torch.randint(0, 100, (2, 8))

        # Training step should return loss
        loss = model.training_step(clean_text)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar loss
        assert loss.item() > 0  # Loss should be positive

    def test_sample_generation(self):
        """Test that model can generate samples."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2, timesteps=10)

        # Generate samples
        batch_size = 2
        seq_len = 8
        samples = model.sample(batch_size=batch_size, seq_len=seq_len, num_steps=5)

        assert samples.shape == (batch_size, seq_len)
        assert samples.dtype == torch.long
        assert torch.all(samples >= 0) and torch.all(samples < 100)

    def test_forward_diffusion_integration(self):
        """Test integration with noise schedule forward diffusion."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2, timesteps=10)

        clean_text = torch.randint(0, 100, (2, 8))
        timesteps = torch.randint(0, 10, (2,))

        # Should be able to apply forward diffusion
        noisy_text, noise = model.add_noise(clean_text, timesteps)

        assert noisy_text.shape == clean_text.shape
        # Noise is in embedding space, so it has an extra dimension
        assert noise.shape == (2, 8, 64)  # (batch, seq_len, d_model)

    def test_parameter_count_reasonable(self):
        """Test that parameter count is reasonable for M2 hardware."""
        model = MercuryModel(vocab_size=32000, d_model=512, num_layers=6)

        total_params = sum(p.numel() for p in model.parameters())

        # Should be around 50M parameters for M2 compatibility
        assert total_params < 100_000_000  # Less than 100M
        assert total_params > 10_000_000  # More than 10M

    def test_different_schedule_types(self):
        """Test that model works with different noise schedules."""
        # Linear schedule
        model_linear = MercuryModel(
            vocab_size=100, d_model=64, num_layers=2, schedule_type="linear"
        )
        clean_text = torch.randint(0, 100, (1, 5))
        loss_linear = model_linear.training_step(clean_text)

        # Cosine schedule
        model_cosine = MercuryModel(
            vocab_size=100, d_model=64, num_layers=2, schedule_type="cosine"
        )
        loss_cosine = model_cosine.training_step(clean_text)

        # Both should produce valid losses
        assert isinstance(loss_linear, torch.Tensor)
        assert isinstance(loss_cosine, torch.Tensor)

    def test_device_compatibility(self):
        """Test that model can be moved to different devices."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2)

        # Should work on CPU by default
        input_ids = torch.randint(0, 100, (1, 5))
        timesteps = torch.randint(0, 1000, (1,))

        output = model(input_ids, timesteps)
        assert output.device == torch.device("cpu")

        # Test moving to MPS if available (for M2)
        if torch.backends.mps.is_available():
            model_mps = model.to("mps")
            input_ids_mps = input_ids.to("mps")
            timesteps_mps = timesteps.to("mps")

            output_mps = model_mps(input_ids_mps, timesteps_mps)
            assert output_mps.device.type == "mps"


class TestMercuryModelIntegration:
    """Integration tests for Mercury model components."""

    def test_noise_schedule_integration(self):
        """Test that noise schedule is properly integrated."""
        model = MercuryModel(vocab_size=100, d_model=64, timesteps=50)

        # Should be able to access noise schedule properties
        betas = model.noise_schedule.get_betas()
        assert betas.shape == (50,)

        alphas = model.noise_schedule.get_alphas()
        assert alphas.shape == (50,)

    def test_transformer_integration(self):
        """Test that transformer is properly integrated."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=3)

        # Should be able to access transformer properties
        assert model.transformer.vocab_size == 100
        assert model.transformer.d_model == 64
        assert model.transformer.num_layers == 3

    def test_end_to_end_training_simulation(self):
        """Test end-to-end training simulation (minimal)."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2, timesteps=10)

        # Simulate a few training steps
        losses = []
        for _ in range(3):
            clean_text = torch.randint(0, 100, (2, 8))
            loss = model.training_step(clean_text)
            losses.append(loss.item())

        # All losses should be valid numbers
        assert all(isinstance(loss, float) and loss > 0 for loss in losses)

    def test_generation_consistency(self):
        """Test that generation is deterministic with same seed."""
        model = MercuryModel(vocab_size=100, d_model=64, num_layers=2, timesteps=10)

        # Generate with same seed
        torch.manual_seed(42)
        samples1 = model.sample(batch_size=1, seq_len=5, num_steps=3)

        torch.manual_seed(42)
        samples2 = model.sample(batch_size=1, seq_len=5, num_steps=3)

        assert torch.equal(samples1, samples2)
