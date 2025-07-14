#!/usr/bin/env python3
"""
Base test class for SEDD tests providing common functionality.
"""

# Add project root to path
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

import torch

sys.path.append(str(Path(__file__).parent.parent))

from tests.fixtures.sedd_fixtures import SEDDTestFixtures, SEDDTestHelpers, SEDDTestValidator


class SEDDBaseTest(unittest.TestCase):
    """Base test class with common SEDD testing functionality."""

    @classmethod
    def setUpClass(cls):
        """Set up class-level fixtures."""
        cls.device = SEDDTestFixtures.get_device()
        cls.fixtures = SEDDTestFixtures()
        cls.helpers = SEDDTestHelpers()
        cls.validator = SEDDTestValidator()

        # Common test parameters
        cls.vocab_size = SEDDTestFixtures.DEFAULT_VOCAB_SIZE
        cls.batch_size = SEDDTestFixtures.DEFAULT_BATCH_SIZE
        cls.seq_len = SEDDTestFixtures.DEFAULT_SEQ_LEN

        print(f"🔧 Running tests on device: {cls.device}")

    def setUp(self):
        """Set up per-test fixtures."""
        # Create fresh test data for each test
        self.test_data = self.fixtures.create_mock_data(
            vocab_size=self.vocab_size,
            batch_size=self.batch_size,
            seq_len=self.seq_len,
            device=self.device,
        )

        # Seed for reproducibility within each test
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)

    def tearDown(self):
        """Clean up after each test."""
        # Clear CUDA cache if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def create_score_network(self, vocab_size: Optional[int] = None, **kwargs):
        """Create a score network with test-appropriate parameters."""
        if vocab_size is None:
            vocab_size = self.vocab_size

        return self.fixtures.create_score_network(
            vocab_size=vocab_size, device=self.device, **kwargs
        )

    def create_sampler(self, **kwargs):
        """Create a basic sampler with test-appropriate parameters."""
        return self.fixtures.create_basic_sampler(
            vocab_size=self.vocab_size, device=self.device, **kwargs
        )

    def create_progressive_sampler(self, **kwargs):
        """Create a progressive sampler with test-appropriate parameters."""
        return self.fixtures.create_progressive_sampler(
            vocab_size=self.vocab_size, device=self.device, **kwargs
        )

    def assert_valid_loss(self, loss: torch.Tensor, name: str = "loss"):
        """Assert that a loss tensor is valid."""
        self.helpers.assert_valid_loss(loss, name)

    def assert_valid_tokens(self, tokens: torch.Tensor, name: str = "tokens"):
        """Assert that token tensors are valid."""
        self.helpers.assert_valid_tokens(tokens, self.vocab_size, name)

    def assert_valid_probabilities(self, probs: torch.Tensor, name: str = "probabilities"):
        """Assert that probabilities are valid."""
        self.helpers.assert_valid_probabilities(probs, name)

    def assert_tensor_shape(self, tensor: torch.Tensor, expected_shape, name: str = "tensor"):
        """Assert tensor has expected shape."""
        self.helpers.assert_valid_tensor_shape(tensor, expected_shape, name)

    def run_timing_test(self, func, *args, **kwargs):
        """Run a timing test and return results."""
        return self.helpers.run_timing_test(func, *args, **kwargs)

    def validate_loss_function(self, loss_fn):
        """Validate a loss function and return results."""
        return self.validator.validate_loss_function(loss_fn, self.test_data)

    def validate_sampler(self, sampler):
        """Validate a sampler and return results."""
        return self.validator.validate_sampler(sampler, self.batch_size, self.seq_len)

    def print_test_result(self, test_name: str, success: bool, details: str = ""):
        """Print formatted test result."""
        status = "✅" if success else "❌"
        print(f"{status} {test_name}")
        if details:
            print(f"   {details}")

    def print_metrics(self, metrics: Dict[str, Any], title: str = "Metrics"):
        """Print formatted metrics."""
        print(f"📊 {title}:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.4f}")
            else:
                print(f"   {key}: {value}")

    def skip_if_no_cuda(self):
        """Skip test if CUDA is not available."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

    def skip_if_large_test(self, vocab_size_threshold: int = 1000):
        """Skip test if it's too large for CI/quick testing."""
        if self.vocab_size > vocab_size_threshold:
            self.skipTest(f"Large test skipped (vocab_size={self.vocab_size})")


class QuickSEDDTest(SEDDBaseTest):
    """Quick test variant with smaller parameters for fast testing."""

    @classmethod
    def setUpClass(cls):
        """Set up class with smaller parameters."""
        super().setUpClass()
        cls.vocab_size = 20  # Much smaller for speed
        cls.batch_size = 2
        cls.seq_len = 4


class LargeSEDDTest(SEDDBaseTest):
    """Large test variant with realistic parameters."""

    @classmethod
    def setUpClass(cls):
        """Set up class with larger parameters."""
        super().setUpClass()
        cls.vocab_size = SEDDTestFixtures.LARGE_VOCAB_SIZE
        cls.batch_size = 4
        cls.seq_len = 16

    def setUp(self):
        """Set up with large test parameters."""
        super().setUp()
        # Skip large tests in quick mode
        import os

        if os.environ.get("QUICK_TESTS", "").lower() == "true":
            self.skipTest("Large test skipped in quick mode")


def run_test_suite(test_classes, verbosity: int = 1, quick_mode: bool = False):
    """Run a test suite with proper setup."""
    import os

    # Set environment for quick tests
    if quick_mode:
        os.environ["QUICK_TESTS"] = "true"

    total_tests = 0
    total_failures = 0
    total_errors = 0

    print("🧪 Running SEDD Test Suite")
    print("=" * 50)

    for test_class in test_classes:
        print(f"\n📋 {test_class.__name__}")
        print("-" * 30)

        # Create test suite
        suite = unittest.TestLoader().loadTestsFromTestCase(test_class)

        # Run tests
        if verbosity == 0:
            # Silent mode
            runner = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w"))
        else:
            runner = unittest.TextTestRunner(verbosity=verbosity)

        result = runner.run(suite)

        # Accumulate results
        total_tests += result.testsRun
        total_failures += len(result.failures)
        total_errors += len(result.errors)

        # Print summary
        if result.wasSuccessful():
            print(f"✅ All {result.testsRun} tests passed")
        else:
            print(f"❌ {len(result.failures)} failures, {len(result.errors)} errors")

            if verbosity > 1:
                for failure in result.failures:
                    print(f"   FAIL: {failure[0]}")
                    print(f"         {failure[1].split('AssertionError:')[-1].strip()}")
                for error in result.errors:
                    print(f"   ERROR: {error[0]}")

    # Final summary
    print("\n" + "=" * 50)
    print(f"🎯 Test Suite Summary")
    print(f"   Total tests: {total_tests}")
    print(f"   Failures: {total_failures}")
    print(f"   Errors: {total_errors}")

    if total_failures == 0 and total_errors == 0:
        print("🎉 All tests passed!")
        return True
    else:
        print("💥 Some tests failed!")
        return False


# Export main classes
__all__ = ["SEDDBaseTest", "QuickSEDDTest", "LargeSEDDTest", "run_test_suite"]
