#!/usr/bin/env python3
"""
Shared fixtures and test data for SEDD tests.

This module provides reusable test fixtures to maintain DRY principles
across the SEDD test suite.
"""

import math

# Add project root to path
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.discrete_diffusion import UniformTransitionMatrix
from src.models.sedd_losses import ConcreteScoreNetwork
from src.models.sedd_sampling import SEDDSampler


class SEDDTestFixtures:
    """Central fixture provider for SEDD tests."""

    # Common test parameters
    DEFAULT_VOCAB_SIZE = 50
    DEFAULT_BATCH_SIZE = 2
    DEFAULT_SEQ_LEN = 8
    LARGE_VOCAB_SIZE = 100
    SMALL_VOCAB_SIZE = 30

    @staticmethod
    def get_device() -> torch.device:
        """Get the appropriate device for testing."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def create_mock_data(
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seq_len: int = DEFAULT_SEQ_LEN,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Create mock data for SEDD testing."""
        if device is None:
            device = SEDDTestFixtures.get_device()

        # Create synthetic but realistic test data
        score_pred = torch.rand(batch_size, seq_len, vocab_size, device=device) + 0.1
        x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        x_clean = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

        # Create proper transition probabilities
        transition_probs = F.softmax(
            torch.rand(batch_size, seq_len, vocab_size, device=device), dim=-1
        )

        # Create optional mask for padding
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        # Randomly mask some positions for realism
        mask[:, -2:] = torch.rand(batch_size, 2) > 0.3  # Some padding

        return {
            "score_pred": score_pred,
            "x_noisy": x_noisy,
            "x_clean": x_clean,
            "transition_probs": transition_probs,
            "mask": mask,
            "timesteps": torch.rand(batch_size, device=device),
        }

    @staticmethod
    def create_score_network(
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        hidden_size: int = 128,
        num_layers: int = 2,
        device: Optional[torch.device] = None,
    ) -> ConcreteScoreNetwork:
        """Create a mock score network for testing."""
        if device is None:
            device = SEDDTestFixtures.get_device()

        config = GPT2Config(
            vocab_size=vocab_size,
            n_embd=hidden_size,
            n_layer=num_layers,
            n_head=min(8, hidden_size // 16),  # Reasonable head count
            n_positions=1024,
        )

        backbone = GPT2Model(config)
        score_network = ConcreteScoreNetwork(
            backbone=backbone, vocab_size=vocab_size, hidden_size=hidden_size
        ).to(device)

        return score_network

    @staticmethod
    def create_transition_matrix(
        vocab_size: int = DEFAULT_VOCAB_SIZE, device: Optional[torch.device] = None
    ) -> UniformTransitionMatrix:
        """Create a transition matrix for testing."""
        if device is None:
            device = SEDDTestFixtures.get_device()

        return UniformTransitionMatrix(vocab_size, device)

    @staticmethod
    def create_basic_sampler(
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        num_steps: int = 10,
        device: Optional[torch.device] = None,
        **kwargs,
    ) -> SEDDSampler:
        """Create a basic SEDD sampler for testing."""
        if device is None:
            device = SEDDTestFixtures.get_device()

        score_network = SEDDTestFixtures.create_score_network(vocab_size=vocab_size, device=device)
        transition_matrix = SEDDTestFixtures.create_transition_matrix(
            vocab_size=vocab_size, device=device
        )

        return SEDDSampler(
            score_network=score_network,
            transition_matrix=transition_matrix,
            vocab_size=vocab_size,
            num_steps=num_steps,
            **kwargs,
        )

    @staticmethod
    def create_progressive_sampler(
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        confidence_threshold: float = 0.7,
        device: Optional[torch.device] = None,
    ) -> SEDDSampler:
        """Create a progressive SEDD sampler for testing."""
        return SEDDTestFixtures.create_basic_sampler(
            vocab_size=vocab_size,
            device=device,
            enable_progressive=True,
            progressive_config={
                "confidence_threshold": confidence_threshold,
                "revelation_strategy": "entropy",
            },
        )

    @staticmethod
    def create_conditional_setup(
        batch_size: int = DEFAULT_BATCH_SIZE,
        seq_len: int = DEFAULT_SEQ_LEN,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        fill_ratio: float = 0.5,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create conditioning setup for conditional generation tests."""
        if device is None:
            device = SEDDTestFixtures.get_device()

        condition = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

        # Fill a portion of the sequence
        fill_start = int(seq_len * (1 - fill_ratio))
        mask[:, fill_start:] = True

        return condition, mask


class SEDDTestHelpers:
    """Helper functions for SEDD tests."""

    @staticmethod
    def assert_valid_tensor_shape(
        tensor: torch.Tensor, expected_shape: Tuple[int, ...], name: str = "tensor"
    ):
        """Assert tensor has the expected shape."""
        assert (
            tensor.shape == expected_shape
        ), f"{name} shape mismatch: expected {expected_shape}, got {tensor.shape}"

    @staticmethod
    def assert_valid_loss(loss: torch.Tensor, name: str = "loss"):
        """Assert that a loss tensor is valid."""
        assert isinstance(loss, torch.Tensor), f"{name} must be a tensor"
        assert loss.dim() == 0, f"{name} must be scalar, got shape {loss.shape}"
        assert loss.item() >= 0.0, f"{name} must be non-negative, got {loss.item()}"
        assert torch.isfinite(loss), f"{name} must be finite, got {loss.item()}"

    @staticmethod
    def assert_valid_probabilities(probs: torch.Tensor, name: str = "probabilities"):
        """Assert that probabilities are valid."""
        assert torch.all(probs >= 0.0), f"{name} must be non-negative"
        assert torch.all(probs <= 1.0), f"{name} must be <= 1.0"

        # Check if they sum to 1 along the last dimension (allowing for small numerical error)
        sums = probs.sum(dim=-1)
        assert torch.allclose(
            sums, torch.ones_like(sums), atol=1e-5
        ), f"{name} must sum to 1.0 along last dimension"

    @staticmethod
    def assert_valid_tokens(tokens: torch.Tensor, vocab_size: int, name: str = "tokens"):
        """Assert that token tensors are valid."""
        assert torch.all(tokens >= 0), f"{name} must be non-negative"
        assert torch.all(tokens < vocab_size), f"{name} must be < vocab_size ({vocab_size})"
        assert tokens.dtype in [
            torch.long,
            torch.int32,
            torch.int64,
        ], f"{name} must be integer type, got {tokens.dtype}"

    @staticmethod
    def assert_confidence_values(confidence: torch.Tensor, name: str = "confidence"):
        """Assert that confidence values are valid."""
        assert torch.all(confidence >= 0.0), f"{name} must be >= 0.0"
        assert torch.all(confidence <= 1.0), f"{name} must be <= 1.0"
        assert torch.isfinite(confidence).all(), f"{name} must be finite"

    @staticmethod
    def assert_schedule_properties(schedule: torch.Tensor, name: str = "schedule"):
        """Assert that a sampling schedule has valid properties."""
        assert len(schedule) > 1, f"{name} must have more than 1 step"
        assert torch.isfinite(schedule).all(), f"{name} must be finite"

        # Should start near 1.0 and end near 0.0
        assert abs(schedule[0].item() - 1.0) < 0.1, f"{name} should start near 1.0"
        assert schedule[-1].item() < 0.2, f"{name} should end near 0.0"

        # Should generally be decreasing
        diffs = schedule[1:] - schedule[:-1]
        decreasing_ratio = (diffs <= 0.001).float().mean()  # Allow small increases
        assert decreasing_ratio > 0.7, f"{name} should be mostly decreasing"

    @staticmethod
    def compute_test_metrics(samples: torch.Tensor, vocab_size: int) -> Dict[str, float]:
        """Compute test metrics for generated samples."""
        # Vocabulary usage
        unique_tokens = torch.unique(samples).numel()
        vocab_usage = unique_tokens / vocab_size

        # Token distribution entropy
        token_counts = torch.bincount(samples.flatten(), minlength=vocab_size).float()
        token_probs = token_counts / token_counts.sum()
        entropy = -(token_probs * torch.log(token_probs + 1e-8)).sum().item()
        max_entropy = math.log(vocab_size)
        normalized_entropy = entropy / max_entropy

        # Repetition rate (simple measure)
        total_tokens = samples.numel()
        repeated_tokens = total_tokens - unique_tokens
        repetition_rate = repeated_tokens / total_tokens

        return {
            "vocab_usage": vocab_usage,
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "repetition_rate": repetition_rate,
            "unique_tokens": unique_tokens,
        }

    @staticmethod
    def run_timing_test(func, *args, warmup_runs: int = 2, test_runs: int = 5, **kwargs):
        """Run a timing test for a function."""
        import time

        # Warm up
        for _ in range(warmup_runs):
            _ = func(*args, **kwargs)

        # Time the function
        times = []
        for _ in range(test_runs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            times.append(end_time - start_time)

        avg_time = sum(times) / len(times)
        std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5

        return {
            "result": result,
            "avg_time": avg_time,
            "std_time": std_time,
            "min_time": min(times),
            "max_time": max(times),
            "times": times,
        }


class SEDDTestValidator:
    """Validation utilities for SEDD tests."""

    @staticmethod
    def validate_loss_function(loss_fn, test_data: Dict[str, torch.Tensor]) -> Dict[str, bool]:
        """Validate a SEDD loss function."""
        results = {}

        # Test basic functionality
        try:
            loss = loss_fn(
                test_data["score_pred"],
                test_data["x_noisy"],
                test_data["x_clean"],
                test_data["transition_probs"],
            )
            SEDDTestHelpers.assert_valid_loss(loss)
            results["basic_functionality"] = True
        except Exception as e:
            print(f"Basic functionality failed: {e}")
            results["basic_functionality"] = False

        # Test with mask
        try:
            loss_masked = loss_fn(
                test_data["score_pred"],
                test_data["x_noisy"],
                test_data["x_clean"],
                test_data["transition_probs"],
                test_data["mask"],
            )
            SEDDTestHelpers.assert_valid_loss(loss_masked)
            results["masked_functionality"] = True
        except Exception as e:
            print(f"Masked functionality failed: {e}")
            results["masked_functionality"] = False

        # Test gradient computation
        try:
            score_pred = test_data["score_pred"].clone().requires_grad_(True)
            loss = loss_fn(
                score_pred,
                test_data["x_noisy"],
                test_data["x_clean"],
                test_data["transition_probs"],
            )
            loss.backward()
            assert score_pred.grad is not None, "Gradients should be computed"
            assert torch.isfinite(score_pred.grad).all(), "Gradients should be finite"
            results["gradient_computation"] = True
        except Exception as e:
            print(f"Gradient computation failed: {e}")
            results["gradient_computation"] = False

        return results

    @staticmethod
    def validate_sampler(
        sampler: SEDDSampler, batch_size: int = 2, seq_len: int = 8
    ) -> Dict[str, bool]:
        """Validate a SEDD sampler."""
        results = {}
        device = sampler.score_network.backbone.device

        # Test basic sampling
        try:
            sampler.score_network.eval()
            samples = sampler.sample(batch_size=batch_size, seq_len=seq_len, device=device)
            SEDDTestHelpers.assert_valid_tokens(samples, sampler.vocab_size)
            SEDDTestHelpers.assert_valid_tensor_shape(samples, (batch_size, seq_len))
            results["basic_sampling"] = True
        except Exception as e:
            print(f"Basic sampling failed: {e}")
            results["basic_sampling"] = False

        # Test conditional sampling
        try:
            condition, mask = SEDDTestFixtures.create_conditional_setup(
                batch_size, seq_len, sampler.vocab_size, device=device
            )
            conditional_samples = sampler.sample_conditional(condition, mask, device)
            SEDDTestHelpers.assert_valid_tokens(conditional_samples, sampler.vocab_size)

            # Check conditioning preservation
            conditioning_preserved = torch.equal(conditional_samples[~mask], condition[~mask])
            assert conditioning_preserved, "Conditioning should be preserved"
            results["conditional_sampling"] = True
        except Exception as e:
            print(f"Conditional sampling failed: {e}")
            results["conditional_sampling"] = False

        # Test progressive sampling if available
        if hasattr(sampler, "enable_progressive") and sampler.enable_progressive:
            try:
                progressive_results = list(
                    sampler.sample(batch_size=1, seq_len=4, device=device, progressive=True)
                )
                assert len(progressive_results) > 0, "Should yield at least one result"

                final_result = progressive_results[-1]
                assert final_result.get("complete", False), "Should complete"
                assert "tokens" in final_result, "Should return tokens"
                results["progressive_sampling"] = True
            except Exception as e:
                print(f"Progressive sampling failed: {e}")
                results["progressive_sampling"] = False

        return results


# Export main classes and functions
__all__ = ["SEDDTestFixtures", "SEDDTestHelpers", "SEDDTestValidator"]
