"""
Unit tests for optimization presets.
Tests both simulated and actual evaluation modes.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.optimization.presets.f1_quality import create_f1_quality_config, run_f1_optimization
from src.optimization.presets.quality import (
    create_quality_config,
    quality_objective_simulated,
    run_quality_optimization,
)
from src.optimization.presets.unified import create_unified_config, run_unified_optimization


class TestOptimizationPresets(unittest.TestCase):
    """Test optimization preset functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.output_dir = Path(self.temp_dir)

    def tearDown(self):
        """Clean up after tests."""
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_quality_config_creation(self):
        """Test quality configuration creation."""
        config = create_quality_config()

        # Check model parameters exist
        self.assertIn("d_model", config.model_params)
        self.assertIn("num_layers", config.model_params)
        self.assertIn("num_heads", config.model_params)
        self.assertIn("max_seq_len", config.model_params)

        # Check training parameters exist
        self.assertIn("learning_rate", config.training_params)
        self.assertIn("batch_size", config.training_params)
        self.assertIn("num_epochs", config.training_params)

        # Check max_seq_len has longer options for quality
        seq_len_choices = config.model_params["max_seq_len"].choices
        self.assertIn(2048, seq_len_choices)

    def test_f1_quality_config_creation(self):
        """Test F1 quality configuration creation."""
        config = create_f1_quality_config()

        # Check parameters are optimized for F1
        self.assertIn("d_model", config.hyperparams)
        self.assertIn("dropout", config.hyperparams)
        self.assertIn("gradient_clip_norm", config.hyperparams)

        # Check appropriate defaults
        self.assertEqual(config.hyperparams["batch_size"].default, 4)
        self.assertEqual(config.hyperparams["num_epochs"].default, 3)

    def test_unified_config_creation(self):
        """Test unified configuration creation with different focuses."""
        # Test quality focus
        quality_config = create_unified_config(focus="quality")
        self.assertIn(512, quality_config.hyperparams["d_model"].choices)
        self.assertIn(768, quality_config.hyperparams["d_model"].choices)

        # Test performance focus
        perf_config = create_unified_config(focus="performance")
        self.assertIn(128, perf_config.hyperparams["d_model"].choices)
        self.assertIn(256, perf_config.hyperparams["d_model"].choices)

        # Test balanced focus
        balanced_config = create_unified_config(focus="balanced")
        self.assertIn(384, balanced_config.hyperparams["d_model"].choices)

    def test_quality_objective_simulated(self):
        """Test simulated quality objective function."""
        # Test with different configurations
        good_config = {
            "learning_rate": 1e-4,
            "batch_size": 4,
            "d_model": 512,
            "num_layers": 8,
            "num_epochs": 20,
            "max_seq_len": 1024,
            "timesteps": 100,
        }

        bad_config = {
            "learning_rate": 1e-2,  # Too high
            "batch_size": 32,  # Too large
            "d_model": 128,  # Too small
            "num_layers": 2,  # Too few
            "num_epochs": 5,  # Too few
            "max_seq_len": 128,  # Too short
            "timesteps": 20,  # Too few
        }

        # Good config should have better score (higher = better, since we negate loss)
        good_score = quality_objective_simulated(good_config)
        bad_score = quality_objective_simulated(bad_config)

        self.assertGreater(good_score, bad_score)

    @patch("src.optimization.presets.quality.OptunaBayesianOptimizer")
    def test_quality_optimization_simulated(self, mock_optimizer_class):
        """Test quality optimization with simulated objective."""
        # Mock the optimizer
        mock_optimizer = MagicMock()
        mock_optimizer.optimize.return_value = {
            "best_config": {
                "learning_rate": 1e-4,
                "batch_size": 4,
                "d_model": 512,
                "num_layers": 8,
                "num_epochs": 15,
                "max_seq_len": 512,
            },
            "best_score": -1.8,  # Negative because we maximize negative loss
        }
        mock_optimizer_class.return_value = mock_optimizer

        # Run optimization with simulated objective
        results = run_quality_optimization(
            strategy="bayesian", trials=5, output_dir=str(self.output_dir), use_actual_eval=False
        )

        # Check results
        self.assertIn("expected_loss", results)
        self.assertIn("best_config", results)
        self.assertLess(results["expected_loss"], 2.5)  # Should be improving

        # Check that results were saved
        results_file = self.output_dir / "optimization_results.json"
        self.assertTrue(results_file.exists())

    @patch("src.optimization.presets.quality.MercuryOptimizer")
    @patch("src.optimization.presets.quality.OptunaBayesianOptimizer")
    def test_quality_optimization_actual(self, mock_optimizer_class, mock_mercury_class):
        """Test quality optimization with actual evaluation."""
        # Mock Mercury optimizer
        mock_mercury = MagicMock()
        mock_mercury.best_trial = {
            "all_metrics": {"training_loss": 1.75, "f1_score": 0.72, "accuracy": 0.81}
        }
        mock_mercury.objective_function.return_value = (
            1.75,
            mock_mercury.best_trial["all_metrics"],
        )
        mock_mercury_class.return_value = mock_mercury

        # Mock search optimizer
        mock_optimizer = MagicMock()
        mock_optimizer.optimize.return_value = {
            "best_config": {"learning_rate": 2e-4, "batch_size": 4, "d_model": 512},
            "best_score": 1.75,
        }
        mock_optimizer_class.return_value = mock_optimizer

        # Run optimization with actual evaluation
        results = run_quality_optimization(
            strategy="bayesian", trials=3, output_dir=str(self.output_dir), use_actual_eval=True
        )

        # Check that actual evaluation was used
        self.assertIn("expected_loss", results)
        self.assertEqual(results["expected_loss"], 1.75)
        mock_mercury_class.assert_called_once()

    @patch("src.optimization.presets.f1_quality.MercuryOptimizer")
    @patch("src.optimization.presets.f1_quality.OptunaBayesianOptimizer")
    def test_f1_optimization(self, mock_optimizer_class, mock_mercury_class):
        """Test F1-based optimization."""
        # Mock Mercury optimizer
        mock_mercury = MagicMock()
        mock_mercury.best_trial = {
            "metrics": {
                "f1_score": 0.78,
                "precision": 0.82,
                "recall": 0.74,
                "accuracy": 0.85,
                "training_loss": 1.42,
            }
        }
        mock_mercury.trial_history = [mock_mercury.best_trial]
        mock_mercury_class.return_value = mock_mercury

        # Mock search optimizer
        mock_optimizer = MagicMock()
        mock_optimizer.optimize.return_value = {
            "best_config": {"learning_rate": 2e-4, "batch_size": 4, "d_model": 384},
            "best_score": 0.78,
        }
        mock_optimizer_class.return_value = mock_optimizer

        # Run F1 optimization
        results = run_f1_optimization(
            strategy="bayesian", trials=5, output_dir=str(self.output_dir)
        )

        # Check results
        self.assertIn("best_f1_score", results)
        self.assertEqual(results["best_f1_score"], 0.78)
        self.assertIn("metrics", results)
        self.assertEqual(results["target_metric"], "f1_score")

        # Check files were saved
        self.assertTrue((self.output_dir / "f1_optimization_results.json").exists())

    @patch("src.optimization.presets.unified.MercuryOptimizer")
    @patch("src.optimization.presets.unified.OptunaBayesianOptimizer")
    def test_unified_optimization(self, mock_optimizer_class, mock_mercury_class):
        """Test unified multi-objective optimization."""
        # Mock Mercury optimizer
        mock_mercury = MagicMock()
        test_metrics = {
            "loss": 1.85,
            "f1_score": 0.75,
            "throughput": 450.0,
            "accuracy": 0.83,
            "params_millions": 25.0,
        }
        mock_mercury.best_trial = {"all_metrics": test_metrics}
        mock_mercury.trial_history = [mock_mercury.best_trial]

        def mock_objective(params):
            return 0.65, test_metrics  # Combined score, metrics

        mock_mercury.objective_function = mock_objective
        mock_mercury_class.return_value = mock_mercury

        # Mock search optimizer
        mock_optimizer = MagicMock()
        mock_optimizer.optimize.return_value = {
            "best_config": {"d_model": 384, "batch_size": 8},
            "best_score": 0.65,
        }
        mock_optimizer_class.return_value = mock_optimizer

        # Run unified optimization
        results = run_unified_optimization(
            strategy="bayesian",
            trials=5,
            output_dir=str(self.output_dir),
            objectives=["loss", "f1_score", "throughput"],
            weights={"loss": 0.3, "f1_score": 0.4, "throughput": 0.3},
            focus="balanced",
        )

        # Check results
        self.assertIn("best_combined_score", results)
        self.assertIn("objectives", results)
        self.assertIn("weights", results)
        self.assertEqual(results["focus"], "balanced")
        self.assertIn("metrics", results)

        # Check multi-objective handling
        self.assertEqual(len(results["objectives"]), 3)
        self.assertAlmostEqual(sum(results["weights"].values()), 1.0)

    def test_unified_config_focuses(self):
        """Test that different focuses create appropriate configurations."""
        # Quality focus should have larger models
        quality_config = create_unified_config(focus="quality")
        quality_dims = quality_config.hyperparams["d_model"].choices

        # Performance focus should have smaller models
        perf_config = create_unified_config(focus="performance")
        perf_dims = perf_config.hyperparams["d_model"].choices

        # Quality should have larger model dimensions
        self.assertGreater(max(quality_dims), max(perf_dims))
        self.assertLess(min(perf_dims), min(quality_dims))

        # Performance should have larger batch sizes
        quality_batch = quality_config.hyperparams["batch_size"].choices
        perf_batch = perf_config.hyperparams["batch_size"].choices
        self.assertGreater(max(perf_batch), max(quality_batch))

    def test_multi_objective_weighting(self):
        """Test that multi-objective weights are properly normalized."""
        from src.optimization.presets.unified import run_unified_optimization

        # Test with unnormalized weights
        test_weights = {"loss": 1.5, "f1_score": 2.0, "throughput": 0.5}

        with patch("src.optimization.presets.unified.MercuryOptimizer") as mock_mercury:
            with patch("src.optimization.presets.unified.OptunaBayesianOptimizer") as mock_opt:
                # Setup minimal mocks
                mock_mercury.return_value.best_trial = None
                mock_mercury.return_value.trial_history = []
                mock_opt.return_value.optimize.return_value = {"best_config": {}, "best_score": 0.5}

                results = run_unified_optimization(
                    strategy="bayesian",
                    trials=1,
                    output_dir=str(self.output_dir),
                    weights=test_weights,
                )

                # Check weights were normalized
                normalized_weights = results["weights"]
                self.assertAlmostEqual(sum(normalized_weights.values()), 1.0)
                self.assertAlmostEqual(
                    normalized_weights["f1_score"] / normalized_weights["throughput"],
                    2.0 / 0.5,  # Original ratio should be preserved
                )


if __name__ == "__main__":
    unittest.main()
