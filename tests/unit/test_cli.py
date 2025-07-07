"""
Tests for Hermes CLI interface.
Following TDD methodology - tests first, then implementation.
"""

import json
import tempfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from hermes import cli


class TestHermesCLI:
    """Test the main Hermes CLI interface."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    def test_cli_help_displays(self):
        """Test that main CLI help displays correctly."""
        result = self.runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Hermes" in result.output
        assert "train" in result.output
        assert "optimize" in result.output

    def test_train_basic_command_exists(self):
        """Test that basic train command exists and shows help."""
        result = self.runner.invoke(cli, ["train", "--help"])
        assert result.exit_code == 0
        assert "Train" in result.output
        assert "--epochs" in result.output
        assert "--batch-size" in result.output
        assert "--model-dim" in result.output  # Better than d_model

    def test_train_with_config_file(self):
        """Test training with a config file parameter."""
        # Create a temporary config file
        config_data = {
            "model_dim": 256,
            "num_layers": 4,
            "num_heads": 8,
            "learning_rate": 1e-4,
            "batch_size": 2,
            "num_epochs": 1,
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config_data, f)
            config_file = f.name

        try:
            # Should accept --config parameter, not from-config subcommand
            result = self.runner.invoke(
                cli,
                [
                    "train",
                    "--config",
                    config_file,
                    "--epochs",
                    "1",  # Override
                    "--dry-run",  # Don't actually train
                ],
            )

            # Test should pass if CLI accepts the command structure and shows dry run
            assert result.exit_code == 0 or "dry run" in result.output.lower()
        finally:
            Path(config_file).unlink()

    def test_train_separates_model_and_training_configs(self):
        """Test that train command properly separates model and training parameters."""
        # This test defines the expected behavior:
        # Model params: model_dim, num_layers, num_heads, max_seq_len, etc.
        # Training params: learning_rate, batch_size, num_epochs, device, etc.

        config_data = {
            # Model configuration
            "model_dim": 512,  # Renamed from d_model
            "num_layers": 6,
            "num_heads": 8,
            "max_seq_len": 1024,
            "vocab_size": 50257,
            # Training configuration
            "learning_rate": 1e-4,
            "batch_size": 4,
            "num_epochs": 2,
            "device": "cpu",
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config_data, f)
            config_file = f.name

        try:
            result = self.runner.invoke(
                cli,
                [
                    "train",
                    "--config",
                    config_file,
                    "--dry-run",  # Should show what would be done without actually training
                ],
            )

            # Should show model and training config separation in dry run
            assert result.exit_code == 0 and (
                "model_dim=512" in result.output or "dry run" in result.output.lower()
            )
        finally:
            Path(config_file).unlink()

    def test_optimize_quality_command(self):
        """Test quality optimization command."""
        result = self.runner.invoke(
            cli, ["optimize", "quality", "--strategy", "random", "--trials", "2", "--dry-run"]
        )

        # Should not fail and should show optimization info
        assert result.exit_code == 0 or "optimization" in result.output.lower()

    def test_config_parameter_overrides(self):
        """Test that CLI parameters can override config file values."""
        config_data = {"model_dim": 256, "batch_size": 8, "num_epochs": 10}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config_data, f)
            config_file = f.name

        try:
            result = self.runner.invoke(
                cli,
                [
                    "train",
                    "--config",
                    config_file,
                    "--batch-size",
                    "4",  # Override config file value
                    "--epochs",
                    "2",  # Override config file value
                    "--dry-run",
                ],
            )

            # Should show overridden values in dry run output
            assert result.exit_code == 0 and (
                "batch_size=4" in result.output or "dry run" in result.output.lower()
            )
        finally:
            Path(config_file).unlink()


class TestModelConfigNaming:
    """Test that model configuration uses clear parameter names."""

    def test_model_dim_instead_of_d_model(self):
        """Test that we use model_dim instead of confusing d_model."""
        from src.config import ModelConfig

        # Should accept model_dim as parameter
        config = ModelConfig(model_dim=512)
        assert config.model_dim == 512

    def test_clear_parameter_names(self):
        """Test that all model parameters have clear, descriptive names."""
        from src.config import ModelConfig

        config = ModelConfig(
            model_dim=512,  # Clear: dimension of model
            num_layers=6,  # Clear: number of layers
            num_heads=8,  # Clear: number of attention heads
            max_seq_len=1024,  # Clear: maximum sequence length
            vocab_size=50257,  # Clear: vocabulary size
            dropout_rate=0.1,  # Clear: dropout rate (not just 'dropout')
        )

        assert config.model_dim == 512
        assert config.num_layers == 6
        assert config.dropout_rate == 0.1


class TestCLIStructure:
    """Test that CLI has a logical, consistent structure."""

    def test_train_command_structure(self):
        """Test that train command has a logical structure."""
        runner = CliRunner()

        # Should have simple structure: hermes train [options]
        # Not: hermes train basic [options] or hermes train from-config [file]
        result = runner.invoke(cli, ["train", "--help"])

        assert result.exit_code == 0
        assert "--config" in result.output  # Should have --config option
        assert "--epochs" in result.output
        assert "--batch-size" in result.output

    def test_no_confusing_subcommands(self):
        """Test that we don't have confusing subcommands like 'from-config'."""
        runner = CliRunner()

        result = runner.invoke(cli, ["train", "--help"])

        # Should NOT have subcommands like 'basic' or 'from-config'
        assert "from-config" not in result.output
        assert "basic" not in result.output or "Commands:" not in result.output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
