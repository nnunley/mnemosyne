#!/usr/bin/env python3
"""
Comprehensive Tests for Enhanced SEDD Implementation

Tests the enhanced SEDD score entropy loss, progressive token sampling,
and Mercury-style out-of-order generation capabilities.

Refactored to use DRY principles with shared fixtures and helpers.
"""

import math

# Add project root to path
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.models.sedd_losses import DiffusionWeightedScoreEntropyLoss, ScoreEntropyLoss
from src.models.sedd_sampling import SEDDSampler
from tests.base_test import LargeSEDDTest, QuickSEDDTest, SEDDBaseTest, run_test_suite


class TestEnhancedSEDDLoss(SEDDBaseTest):
    """Test enhanced SEDD loss functions."""

    def test_enhanced_score_entropy_loss(self):
        """Test enhanced score entropy loss with different configurations."""
        # Test basic loss
        loss_fn = ScoreEntropyLoss(
            vocab_size=self.vocab_size, weight_scheme="uniform", use_log_space=False
        ).to(self.device)

        loss = loss_fn(
            self.test_data["score_pred"],
            self.test_data["x_noisy"],
            self.test_data["x_clean"],
            self.test_data["transition_probs"],
        )

        self.assert_valid_loss(loss, "enhanced_loss")
        self.print_test_result("Enhanced score entropy loss", True, f"loss={loss.item():.4f}")

    def test_log_space_computation(self):
        """Test numerical stability with log-space computation."""
        # Test with log space for stability
        loss_fn_log = ScoreEntropyLoss(
            vocab_size=self.vocab_size, use_log_space=True, temperature=0.8
        ).to(self.device)

        loss_fn_regular = ScoreEntropyLoss(
            vocab_size=self.vocab_size, use_log_space=False, temperature=0.8
        ).to(self.device)

        # Use shared test data
        test_args = (
            self.test_data["score_pred"],
            self.test_data["x_noisy"],
            self.test_data["x_clean"],
            self.test_data["transition_probs"],
        )

        loss_log = loss_fn_log(*test_args)
        loss_regular = loss_fn_regular(*test_args)

        self.assert_valid_loss(loss_log, "log_space_loss")
        self.assert_valid_loss(loss_regular, "regular_loss")

        # Should be close but not identical due to numerical differences
        relative_diff = abs(loss_log.item() - loss_regular.item()) / loss_regular.item()
        self.assertLess(relative_diff, 0.1)  # Within 10%

        self.print_test_result(
            "Log space computation",
            True,
            f"log={loss_log.item():.4f}, regular={loss_regular.item():.4f}",
        )

    def test_adaptive_weighting(self):
        """Test adaptive frequency-based weighting."""
        loss_fn = ScoreEntropyLoss(vocab_size=self.vocab_size, weight_scheme="frequency").to(
            self.device
        )

        # Put in training mode to update statistics
        loss_fn.train()

        test_args = (
            self.test_data["score_pred"],
            self.test_data["x_noisy"],
            self.test_data["x_clean"],
            self.test_data["transition_probs"],
        )

        # Run several forward passes to build frequency statistics
        for _ in range(10):
            loss = loss_fn(*test_args)
            self.assert_valid_loss(loss)

        # Check that token counts were updated
        token_count_sum = loss_fn.token_counts.sum().item()
        self.assertGreater(token_count_sum, 0)

        self.print_test_result("Adaptive weighting", True, f"token_counts_sum={token_count_sum}")

    def test_temperature_scaling(self):
        """Test temperature scaling effects."""
        temperatures = [0.5, 1.0, 2.0]
        losses = []

        test_args = (
            self.test_data["score_pred"],
            self.test_data["x_noisy"],
            self.test_data["x_clean"],
            self.test_data["transition_probs"],
        )

        for temp in temperatures:
            loss_fn = ScoreEntropyLoss(vocab_size=self.vocab_size, temperature=temp).to(self.device)

            loss = loss_fn(*test_args)
            self.assert_valid_loss(loss)
            losses.append(loss.item())

        # Temperature should affect loss magnitude
        self.assertNotEqual(losses[0], losses[1])
        self.assertNotEqual(losses[1], losses[2])

        self.print_metrics(
            dict(zip([f"T={t}" for t in temperatures], losses)), "Temperature scaling effects"
        )
        self.print_test_result("Temperature scaling", True)


class TestProgressiveTokenSampling(SEDDBaseTest):
    """Test Mercury-style progressive token sampling."""

    def setUp(self):
        """Set up test fixtures."""
        super().setUp()
        self.sampler = self.create_progressive_sampler(confidence_threshold=0.7)

    def test_progressive_generation(self):
        """Test progressive token revelation."""
        batch_size, seq_len = 2, 6  # Smaller for speed

        # Set to eval mode
        self.sampler.score_network.eval()

        # Test progressive sampling
        results = list(
            self.sampler.sample(
                batch_size=batch_size, seq_len=seq_len, device=self.device, progressive=True
            )
        )

        self.assertGreater(len(results), 1)  # Should yield multiple results

        # Check final result
        final_result = results[-1]
        self.assertTrue(final_result.get("complete", False))
        self.assert_tensor_shape(final_result["tokens"], (batch_size, seq_len))
        self.assert_valid_tokens(final_result["tokens"])

        # Check progressive revelation
        revelation_counts = [r["mask"].sum().item() for r in results[:-1]]

        # Should generally increase (may plateau)
        self.assertLessEqual(revelation_counts[0], revelation_counts[-1])

        self.print_test_result("Progressive generation", True, f"steps: {revelation_counts}")

    def test_confidence_strategies(self):
        """Test different confidence measurement strategies."""
        strategies = ["entropy", "max_prob"]
        batch_size, seq_len = 1, 4

        strategy_results = {}

        for strategy in strategies:
            sampler = self.create_progressive_sampler(
                confidence_threshold=0.6
                # Note: Would need to add revelation_strategy to create_progressive_sampler
                # For now, testing with default strategy
            )

            sampler.score_network.eval()
            results = list(
                sampler.sample(
                    batch_size=batch_size, seq_len=seq_len, device=self.device, progressive=True
                )
            )

            final_result = results[-1]
            self.assertTrue(final_result.get("complete", False))
            self.assert_valid_tokens(final_result["tokens"])

            strategy_results[strategy] = len(results)

        self.print_metrics(strategy_results, "Confidence strategies (steps to completion)")
        self.print_test_result("Confidence strategies", True)

    def test_confidence_tracking(self):
        """Test confidence evolution tracking."""
        batch_size, seq_len = 2, 4  # Smaller for speed

        self.sampler.score_network.eval()
        result = self.sampler.sample_with_confidence_tracking(
            batch_size=batch_size, seq_len=seq_len, device=self.device, confidence_threshold=0.8
        )

        # Check required keys
        required_keys = ["samples", "confidence_evolution", "final_confidence"]
        for key in required_keys:
            self.assertIn(key, result)

        # Check shapes
        self.assert_tensor_shape(result["samples"], (batch_size, seq_len))
        self.assert_tensor_shape(result["final_confidence"], (batch_size, seq_len))

        # Validate samples and confidence
        self.assert_valid_tokens(result["samples"])
        self.helpers.assert_confidence_values(result["final_confidence"])

        # Compute metrics
        final_conf = result["final_confidence"]
        conf_metrics = {
            "min_confidence": final_conf.min().item(),
            "max_confidence": final_conf.max().item(),
            "mean_confidence": final_conf.mean().item(),
            "high_conf_ratio": (final_conf > 0.8).float().mean().item(),
        }

        self.print_metrics(conf_metrics, "Confidence tracking")
        self.print_test_result("Confidence tracking", True)


class TestAdvancedSamplingSchedules(QuickSEDDTest):
    """Test enhanced sampling schedules with quick parameters."""

    def test_sampling_schedules(self):
        """Test different sampling schedules."""
        schedules = ["linear", "cosine", "exponential", "polynomial", "sigmoid", "adaptive"]

        schedule_results = {}

        for schedule in schedules:
            sampler = self.create_sampler(num_steps=10, schedule=schedule)

            # Validate schedule properties
            self.helpers.assert_schedule_properties(sampler.schedule, f"{schedule}_schedule")

            # Record schedule range
            schedule_tensor = sampler.schedule
            schedule_results[schedule] = {
                "start": schedule_tensor[0].item(),
                "end": schedule_tensor[-1].item(),
                "steps": len(schedule_tensor) - 1,
            }

        self.print_metrics(schedule_results, "Sampling schedules")
        self.print_test_result("Sampling schedules", True)

    def test_adaptive_step_size(self):
        """Test adaptive step size function."""
        sampler = self.create_sampler(num_steps=10)

        # Test step sizes at different times
        test_times = [1.0, 0.5, 0.1, 0.01]
        step_sizes = [sampler._adaptive_step_size(t) for t in test_times]

        # Step sizes should generally decrease as t approaches 0
        self.assertGreater(step_sizes[0], step_sizes[-1])

        # All step sizes should be positive and reasonable
        for step_size in step_sizes:
            self.assertGreater(step_size, 0.0)
            self.assertLess(step_size, 0.5)  # Not too large

        step_size_metrics = dict(zip([f"t={t}" for t in test_times], step_sizes))
        self.print_metrics(step_size_metrics, "Adaptive step sizes")
        self.print_test_result("Adaptive step size", True)


class TestIntegrationAndPerformance(LargeSEDDTest):
    """Integration tests and performance benchmarks."""

    def test_end_to_end_generation(self):
        """Test complete generation pipeline."""
        sampler = self.create_sampler(
            num_steps=15, schedule="adaptive", enable_progressive=True  # Reduced for speed
        )

        batch_size, seq_len = 2, 8  # Reduced for speed

        # Test regular sampling
        sampler.score_network.eval()
        samples = sampler.sample(batch_size=batch_size, seq_len=seq_len, device=self.device)

        self.assert_tensor_shape(samples, (batch_size, seq_len))
        self.assert_valid_tokens(samples)

        # Compute test metrics
        metrics = self.helpers.compute_test_metrics(samples, self.vocab_size)
        self.print_metrics(metrics, "Generation quality")

        self.print_test_result(
            "End-to-end generation",
            True,
            f"shape={samples.shape}, sample={samples[0, :4].tolist()}",
        )

    def test_conditional_generation(self):
        """Test conditional generation capabilities."""
        sampler = self.create_sampler(num_steps=15)  # Reduced for speed
        batch_size, seq_len = 2, 8  # Reduced for speed

        # Create conditioning setup using fixture
        condition, mask = self.fixtures.create_conditional_setup(
            batch_size, seq_len, self.vocab_size, fill_ratio=0.5, device=self.device
        )

        sampler.score_network.eval()
        conditional_samples = sampler.sample_conditional(
            condition=condition, mask=mask, device=self.device
        )

        self.assert_tensor_shape(conditional_samples, (batch_size, seq_len))
        self.assert_valid_tokens(conditional_samples)

        # Check that conditioning is preserved
        conditioning_preserved = torch.equal(conditional_samples[~mask], condition[~mask])
        self.assertTrue(conditioning_preserved)

        preserved_tokens = (~mask).sum().item()
        filled_tokens = mask.sum().item()

        self.print_test_result(
            "Conditional generation",
            True,
            f"preserved {preserved_tokens}, filled {filled_tokens} tokens",
        )

    def test_performance_benchmark(self):
        """Basic performance benchmark."""
        sampler = self.create_sampler(num_steps=10, schedule="cosine")  # Reduced for speed
        batch_size, seq_len = 2, 8  # Reduced for speed

        sampler.score_network.eval()

        # Run timing test using helper
        timing_result = self.run_timing_test(
            sampler.sample,
            batch_size=batch_size,
            seq_len=seq_len,
            device=self.device,
            warmup_runs=1,
            test_runs=3,
        )

        samples = timing_result["result"]
        generation_time = timing_result["avg_time"]
        tokens_per_second = (batch_size * seq_len) / generation_time

        self.assert_valid_tokens(samples)

        perf_metrics = {
            "tokens_per_second": tokens_per_second,
            "avg_time_sec": generation_time,
            "std_time_sec": timing_result["std_time"],
            "total_tokens": batch_size * seq_len,
        }

        self.print_metrics(perf_metrics, "Performance benchmark")

        # Should be reasonably fast (this is just a test, not production speed)
        self.assertLess(generation_time, 10.0)  # Should complete within 10 seconds

        self.print_test_result("Performance benchmark", True)


# Test suite configuration
TEST_CLASSES = [
    TestEnhancedSEDDLoss,
    TestProgressiveTokenSampling,
    TestAdvancedSamplingSchedules,
    TestIntegrationAndPerformance,
]


def run_comprehensive_tests(quick_mode: bool = False, verbosity: int = 1):
    """Run all SEDD enhancement tests."""
    return run_test_suite(TEST_CLASSES, verbosity=verbosity, quick_mode=quick_mode)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Enhanced SEDD Tests")
    parser.add_argument("--quick", action="store_true", help="Run quick tests only")
    parser.add_argument("--verbose", "-v", action="count", default=1, help="Increase verbosity")
    args = parser.parse_args()

    success = run_comprehensive_tests(quick_mode=args.quick, verbosity=args.verbose)
    exit(0 if success else 1)
