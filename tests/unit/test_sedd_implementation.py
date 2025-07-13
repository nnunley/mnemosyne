"""
Unit tests for SEDD (Score Entropy Discrete Diffusion) implementation.

Tests the core SEDD components: score entropy loss, discrete Tweedie sampling,
graph-based transitions, and the complete model integration.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from src.models.sedd_graphs import Absorbing, ContinuousTimeDiscreteDiffusion, Uniform
from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss
from src.models.sedd_model import SEDDConfig, SEDDModel, create_sedd_model
from src.models.sedd_sampling import DiscreteTweedie, SEDDSampler


class TestSEDDGraphs:
    """Test graph-based transition matrices."""

    @pytest.fixture
    def uniform_graph(self):
        return Uniform(vocab_size=10)

    @pytest.fixture
    def absorbing_graph(self):
        return Absorbing(vocab_size=10, absorbing_state=0)

    def test_uniform_graph_rate(self, uniform_graph):
        """Test uniform graph rate computation."""
        i = torch.tensor([0, 1, 5, 9])
        rates = uniform_graph.rate(i)

        # Check shape
        assert rates.shape == (4, 10)

        # Check row sums (should be close to 0)
        row_sums = rates.sum(dim=-1)
        assert torch.allclose(row_sums, torch.zeros_like(row_sums), atol=1e-6)

        # Check off-diagonal entries
        expected_off_diag = 1.0 / 10.0
        for idx, state in enumerate(i):
            rate_row = rates[idx]
            off_diag_mask = torch.arange(10) != state
            assert torch.allclose(
                rate_row[off_diag_mask], torch.full_like(rate_row[off_diag_mask], expected_off_diag)
            )

    def test_uniform_graph_transition(self, uniform_graph):
        """Test uniform graph transition probabilities."""
        i = torch.tensor([0, 1, 5, 9])
        sigma = torch.tensor([0.1, 0.5, 1.0, 2.0])

        probs = uniform_graph.transition(i, sigma)

        # Check shape
        assert probs.shape == (4, 10)

        # Check probability conservation
        prob_sums = probs.sum(dim=-1)
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums))

        # Check non-negativity
        assert (probs >= 0).all()

        # Test limit behavior: at sigma=0, should be identity
        probs_zero = uniform_graph.transition(i, torch.zeros_like(sigma))
        expected_identity = torch.zeros(4, 10)
        expected_identity[torch.arange(4), i] = 1.0
        assert torch.allclose(probs_zero, expected_identity, atol=1e-6)

    def test_absorbing_graph_rate(self, absorbing_graph):
        """Test absorbing graph rate computation."""
        i = torch.tensor([0, 1, 5, 9])  # Include absorbing state (0)
        rates = absorbing_graph.rate(i)

        # Check shape
        assert rates.shape == (4, 10)

        # Check row sums for non-absorbing states
        non_absorbing_mask = i != 0
        if non_absorbing_mask.any():
            non_abs_sums = rates[non_absorbing_mask].sum(dim=-1)
            assert torch.allclose(non_abs_sums, torch.zeros_like(non_abs_sums), atol=1e-6)

        # Check absorbing state (should have zero rate)
        absorbing_mask = i == 0
        if absorbing_mask.any():
            abs_rates = rates[absorbing_mask]
            assert torch.allclose(abs_rates, torch.zeros_like(abs_rates))

    def test_absorbing_graph_transition(self, absorbing_graph):
        """Test absorbing graph transition probabilities."""
        i = torch.tensor([0, 1, 5, 9])
        sigma = torch.tensor([0.1, 0.5, 1.0, 2.0])

        probs = absorbing_graph.transition(i, sigma)

        # Check shape and probability conservation
        assert probs.shape == (4, 10)
        prob_sums = probs.sum(dim=-1)
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums))

        # Check absorbing state behavior
        absorbing_mask = i == 0
        if absorbing_mask.any():
            # Absorbing state should stay in absorbing state
            absorbing_probs = probs[absorbing_mask]
            expected_absorbing = torch.zeros_like(absorbing_probs)
            expected_absorbing[:, 0] = 1.0
            assert torch.allclose(absorbing_probs, expected_absorbing)

    def test_continuous_diffusion(self, uniform_graph):
        """Test continuous-time discrete diffusion."""
        diffusion = ContinuousTimeDiscreteDiffusion(uniform_graph)

        # Test sigma function
        t = torch.tensor([0.0, 0.5, 1.0])
        sigma_vals = diffusion.sigma(t)
        assert sigma_vals.shape == t.shape
        assert sigma_vals[0] >= diffusion.sigma_min
        assert sigma_vals[-1] <= diffusion.sigma_max

        # Test sampling
        batch_size, seq_len = 4, 8
        x_start = torch.randint(0, 10, (batch_size, seq_len))
        t_batch = torch.rand(batch_size)

        x_t = diffusion.q_sample(x_start, t_batch)
        assert x_t.shape == x_start.shape
        assert (x_t >= 0).all() and (x_t < 10).all()

        # Test transition probabilities
        probs = diffusion.get_transition_probs(x_start, x_t, t_batch)
        assert probs.shape == (batch_size, seq_len, 10)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size, seq_len))


class TestSEDDLosses:
    """Test SEDD loss functions."""

    @pytest.fixture
    def score_entropy_loss(self):
        return ScoreEntropyLoss(vocab_size=10)

    def test_score_entropy_loss_forward(self, score_entropy_loss):
        """Test score entropy loss computation."""
        batch_size, seq_len, vocab_size = 4, 8, 10

        # Create mock data
        score_pred = torch.rand(batch_size, seq_len, vocab_size) + 0.1
        x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len))
        x_clean = torch.randint(0, vocab_size, (batch_size, seq_len))
        transition_probs = F.softmax(torch.rand(batch_size, seq_len, vocab_size), dim=-1)

        # Compute loss
        loss = score_entropy_loss(score_pred, x_noisy, x_clean, transition_probs)

        # Check loss properties
        assert loss.item() >= 0, "Score entropy loss should be non-negative"
        assert not torch.isnan(loss), "Loss should not be NaN"
        assert not torch.isinf(loss), "Loss should not be infinite"

    def test_score_entropy_loss_with_mask(self, score_entropy_loss):
        """Test score entropy loss with padding mask."""
        batch_size, seq_len, vocab_size = 4, 8, 10

        score_pred = torch.rand(batch_size, seq_len, vocab_size) + 0.1
        x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len))
        x_clean = torch.randint(0, vocab_size, (batch_size, seq_len))
        transition_probs = F.softmax(torch.rand(batch_size, seq_len, vocab_size), dim=-1)

        # Create mask (first half valid, second half padding)
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[:, : seq_len // 2] = True

        loss_masked = score_entropy_loss(score_pred, x_noisy, x_clean, transition_probs, mask)
        loss_full = score_entropy_loss(score_pred, x_noisy, x_clean, transition_probs)

        # Masked loss should be different from full loss
        assert not torch.allclose(loss_masked, loss_full)

    def test_k_function(self, score_entropy_loss):
        """Test the K function K(a) = a(log(a) - 1)."""
        # Test specific values
        a = torch.tensor([1.0, math.e, 2.0])
        k_vals = score_entropy_loss._k_function(a)

        # K(1) = 1(log(1) - 1) = 1(0 - 1) = -1
        assert torch.allclose(k_vals[0], torch.tensor(-1.0))

        # K(e) = e(log(e) - 1) = e(1 - 1) = 0
        assert torch.allclose(k_vals[1], torch.tensor(0.0), atol=1e-6)

        # All values should be finite
        assert torch.isfinite(k_vals).all()

    def test_concrete_score_network(self):
        """Test concrete score network architecture."""
        from transformers import GPT2Config, GPT2Model

        vocab_size = 50
        hidden_size = 64

        config = GPT2Config(vocab_size=vocab_size, n_embd=hidden_size, n_layer=2, n_head=4)
        backbone = GPT2Model(config)

        score_net = ConcreteScoreNetwork(
            backbone=backbone, vocab_size=vocab_size, hidden_size=hidden_size
        )

        # Test forward pass
        batch_size, seq_len = 4, 16
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        time = torch.rand(batch_size)

        scores = score_net(input_ids, time)

        # Check output shape and properties
        assert scores.shape == (batch_size, seq_len, vocab_size)
        assert (scores >= 0).all(), "Scores should be non-negative (Softplus output)"

        # Check that current token scores are masked to 0
        for i in range(batch_size):
            for j in range(seq_len):
                current_token = input_ids[i, j].item()
                assert scores[i, j, current_token].item() == 0.0, "Current token scores should be 0"


class TestSEDDSampling:
    """Test SEDD sampling methods."""

    @pytest.fixture
    def setup_sampling(self):
        vocab_size = 20
        uniform_graph = Uniform(vocab_size)

        # Create mock score network
        from transformers import GPT2Config, GPT2Model

        config = GPT2Config(vocab_size=vocab_size, n_embd=64, n_layer=2, n_head=4)
        backbone = GPT2Model(config)
        score_network = ConcreteScoreNetwork(backbone, vocab_size, 64)

        # Create Tweedie denoiser
        tweedie = DiscreteTweedie(uniform_graph, vocab_size)

        return {
            "graph": uniform_graph,
            "score_network": score_network,
            "tweedie": tweedie,
            "vocab_size": vocab_size,
        }

    def test_discrete_tweedie_denoise(self, setup_sampling):
        """Test discrete Tweedie denoising."""
        tweedie = setup_sampling["tweedie"]
        vocab_size = setup_sampling["vocab_size"]

        batch_size, seq_len = 4, 8
        x_t = torch.randint(0, vocab_size, (batch_size, seq_len))
        scores = torch.rand(batch_size, seq_len, vocab_size) + 0.1
        t = torch.tensor([0.1, 0.5, 1.0, 2.0])

        # Test denoising
        x_denoised = tweedie.denoise(x_t, scores, t)
        assert x_denoised.shape == x_t.shape
        assert (x_denoised >= 0).all() and (x_denoised < vocab_size).all()

        # Test with probability output
        x_denoised_stoch, probs = tweedie.denoise(x_t, scores, t, return_probs=True)
        assert x_denoised_stoch.shape == x_t.shape
        assert probs.shape == (batch_size, seq_len, vocab_size)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size, seq_len))

    def test_sedd_sampler_unconditional(self, setup_sampling):
        """Test SEDD unconditional sampling."""
        sampler_config = {"num_steps": 10, "sampler_type": "tweedie", "schedule": "linear"}

        sampler = SEDDSampler(
            score_network=setup_sampling["score_network"],
            transition_matrix=setup_sampling["graph"],
            vocab_size=setup_sampling["vocab_size"],
            **sampler_config,
        )

        # Test sampling
        batch_size, seq_len = 2, 8
        device = torch.device("cpu")

        samples = sampler.sample(batch_size, seq_len, device)
        assert samples.shape == (batch_size, seq_len)
        assert (samples >= 0).all() and (samples < setup_sampling["vocab_size"]).all()

        # Test with trajectory
        samples_traj, trajectory = sampler.sample(
            batch_size, seq_len, device, return_trajectory=True
        )
        assert len(trajectory) == sampler_config["num_steps"] + 1
        assert all(t.shape == (batch_size, seq_len) for t in trajectory)

    def test_sedd_sampler_conditional(self, setup_sampling):
        """Test SEDD conditional sampling."""
        sampler_config = {"num_steps": 5, "sampler_type": "tweedie", "schedule": "linear"}

        sampler = SEDDSampler(
            score_network=setup_sampling["score_network"],
            transition_matrix=setup_sampling["graph"],
            vocab_size=setup_sampling["vocab_size"],
            **sampler_config,
        )

        # Test conditional sampling
        batch_size, seq_len = 2, 8
        device = torch.device("cpu")

        condition = torch.randint(0, setup_sampling["vocab_size"], (batch_size, seq_len))
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[:, seq_len // 2 :] = True  # Fill second half

        conditional_samples = sampler.sample_conditional(condition, mask, device)

        # Check shape and conditioning preservation
        assert conditional_samples.shape == condition.shape
        assert torch.equal(conditional_samples[~mask], condition[~mask])


class TestSEDDModel:
    """Test complete SEDD model."""

    @pytest.fixture
    def sedd_model(self):
        config = SEDDConfig(
            vocab_size=100,
            hidden_size=128,
            num_layers=2,
            num_heads=4,
            num_timesteps=50,
            num_sampling_steps=10,
        )
        return create_sedd_model(config)

    def test_model_forward(self, sedd_model):
        """Test SEDD model forward pass."""
        batch_size, seq_len = 4, 16
        input_ids = torch.randint(0, 100, (batch_size, seq_len))

        # Test training forward pass
        outputs = sedd_model(input_ids, return_dict=True)

        assert "loss" in outputs
        assert "scores" in outputs
        assert "x_noisy" in outputs

        loss = outputs["loss"]
        assert loss.item() >= 0
        assert not torch.isnan(loss)

        scores = outputs["scores"]
        assert scores.shape == (batch_size, seq_len, 100)
        assert (scores >= 0).all()

    def test_model_generation(self, sedd_model):
        """Test SEDD model generation."""
        # Test unconditional generation
        generated = sedd_model.generate(max_length=16, num_samples=2, return_dict=True)

        assert "sequences" in generated
        sequences = generated["sequences"]
        assert sequences.shape == (2, 16)
        assert (sequences >= 0).all() and (sequences < 100).all()

        # Test conditional generation
        condition = torch.randint(0, 100, (2, 8))
        conditional = sedd_model.generate(input_ids=condition, max_length=16, return_dict=True)

        cond_sequences = conditional["sequences"]
        assert cond_sequences.shape == (2, 16)
        assert torch.equal(cond_sequences[:, :8], condition)

    def test_model_infill(self, sedd_model):
        """Test SEDD model infilling."""
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, 100, (batch_size, seq_len))

        # Create mask for middle positions
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[:, 6:10] = True

        filled = sedd_model.infill(input_ids, mask)

        # Check shape and preservation of non-masked positions
        assert filled.shape == input_ids.shape
        assert torch.equal(filled[~mask], input_ids[~mask])
        assert (filled >= 0).all() and (filled < 100).all()

    def test_model_config_serialization(self, sedd_model):
        """Test that model config can be serialized."""
        config_dict = sedd_model.config.__dict__

        # Check that important config parameters are present
        assert "vocab_size" in config_dict
        assert "hidden_size" in config_dict
        assert "graph_type" in config_dict
        assert "loss_type" in config_dict

        # Test creating model from dict
        new_model = create_sedd_model(config_dict)
        assert new_model.config.vocab_size == sedd_model.config.vocab_size
        assert new_model.config.graph_type == sedd_model.config.graph_type


class TestSEDDIntegration:
    """Integration tests for SEDD components."""

    def test_end_to_end_training_step(self):
        """Test a complete training step."""
        # Create small model for testing
        config = SEDDConfig(
            vocab_size=50, hidden_size=64, num_layers=1, num_heads=2, num_timesteps=20
        )
        model = create_sedd_model(config)

        # Create optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # Create mock batch
        batch_size, seq_len = 4, 8
        input_ids = torch.randint(0, 50, (batch_size, seq_len))

        # Training step
        model.train()
        optimizer.zero_grad()

        outputs = model(input_ids, return_dict=True)
        loss = outputs["loss"]

        loss.backward()
        optimizer.step()

        # Check that gradients were computed
        assert any(p.grad is not None for p in model.parameters())

        # Check loss is reasonable
        assert 0 <= loss.item() <= 100  # Should be reasonable range

    def test_generation_quality_basic(self):
        """Basic test that generation produces reasonable outputs."""
        config = SEDDConfig(
            vocab_size=20, hidden_size=32, num_layers=1, num_heads=2, num_sampling_steps=5
        )
        model = create_sedd_model(config)

        # Generate samples
        samples = model.generate(max_length=8, num_samples=4, return_dict=True)
        sequences = samples["sequences"]

        # Basic quality checks
        assert sequences.shape == (4, 8)
        assert (sequences >= 0).all() and (sequences < 20).all()

        # Check that generated sequences are not all the same
        assert not torch.equal(sequences[0], sequences[1])

    def test_memory_efficiency(self):
        """Test that model doesn't use excessive memory."""
        config = SEDDConfig(vocab_size=1000, hidden_size=128, num_layers=2, num_heads=4)
        model = create_sedd_model(config)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())

        # Should be reasonable for a small model (< 10M parameters)
        assert num_params < 10_000_000

        # Test forward pass doesn't crash with reasonable batch size
        batch_size, seq_len = 8, 64
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids, return_dict=True)
            loss = outputs["loss"]

        assert torch.isfinite(loss)


# Run basic functionality test
if __name__ == "__main__":
    print("Running basic SEDD functionality test...")

    # Test graph creation
    uniform = Uniform(10)
    absorbing = Absorbing(10, 0)
    print("✓ Graphs created successfully")

    # Test loss function
    loss_fn = ScoreEntropyLoss(10)
    print("✓ Loss function created successfully")

    # Test model creation
    config = SEDDConfig(vocab_size=50, hidden_size=32, num_layers=1, num_heads=2)
    model = create_sedd_model(config)
    print("✓ Model created successfully")

    # Test forward pass
    input_ids = torch.randint(0, 50, (2, 8))
    outputs = model(input_ids, return_dict=True)
    print(f"✓ Forward pass successful, loss: {outputs['loss'].item():.4f}")

    # Test generation
    generated = model.generate(max_length=8, num_samples=2)
    print(f"✓ Generation successful, shape: {generated.shape}")

    print("All basic tests passed! 🎉")
