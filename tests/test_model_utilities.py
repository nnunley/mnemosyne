#!/usr/bin/env python3
"""
Test the model testing utilities to ensure they work correctly.
"""

import unittest

import torch

from tests.base_test import SEDDBaseTest
from tests.fixtures.model_test_utilities import InfrastructureTestUtilities, ModelTestUtilities


class TestModelUtilities(SEDDBaseTest):
    """Test the reusable model testing utilities."""

    def test_mnemosyne_model_creation(self):
        """Test Mnemosyne model creation utility."""
        # Test basic model
        model = ModelTestUtilities.create_test_mnemosyne_model(vocab_size=100)
        self.assertIsNotNone(model)

        # Test with memory
        model_with_memory = ModelTestUtilities.create_test_mnemosyne_model(
            vocab_size=100, use_memory=True
        )
        self.assertIsNotNone(model_with_memory)

        self.print_test_result("Mnemosyne model creation", True)

    def test_model_forward_pass_utility(self):
        """Test the model forward pass testing utility."""
        model = ModelTestUtilities.create_test_mnemosyne_model(vocab_size=50)

        results = ModelTestUtilities.test_model_forward_pass(
            model=model, vocab_size=50, batch_size=2, seq_len=8, device=self.device
        )

        # Validate results
        self.assertTrue(results["success"])
        self.assertIn("forward_time", results)
        self.assertIn("model_params", results)
        self.assertGreater(results["model_params"], 0)

        self.print_metrics(results, "Model forward pass test")
        self.print_test_result("Model forward pass utility", True)

    def test_gpu_availability_utility(self):
        """Test GPU availability testing utility."""
        results = InfrastructureTestUtilities.test_gpu_availability()

        # Should always work, even if no GPU
        self.assertIn("cuda_available", results)
        self.assertIn("gpu_count", results)
        self.assertIsInstance(results["cuda_available"], bool)

        self.print_metrics(results, "GPU availability")
        self.print_test_result("GPU availability utility", True)


if __name__ == "__main__":
    unittest.main()
