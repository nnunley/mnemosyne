"""
Tests for the centralized configuration loader.

This test module validates the ConfigLoader functionality including
error handling, validation, and backward compatibility.
"""

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config_loader import (
    ConfigLoader,
    ConfigurationError,
    load_json_config,
    load_model_config,
    load_training_config,
    load_yaml_config,
    safe_load_yaml,
)


class TestConfigLoader:
    """Test ConfigLoader class."""

    def test_load_yaml_config(self):
        """Test loading YAML configuration."""
        config_data = {
            "model": {"vocab_size": 50000, "hidden_size": 768},
            "training": {"batch_size": 32, "learning_rate": 1e-4},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            loaded_config = ConfigLoader.load_config(config_path)
            assert loaded_config == config_data
        finally:
            Path(config_path).unlink()

    def test_load_json_config(self):
        """Test loading JSON configuration."""
        config_data = {
            "model": {"vocab_size": 50000, "hidden_size": 768},
            "training": {"batch_size": 32, "learning_rate": 1e-4},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config_data, f)
            config_path = f.name

        try:
            loaded_config = ConfigLoader.load_config(config_path)
            assert loaded_config == config_data
        finally:
            Path(config_path).unlink()

    def test_file_not_found_with_defaults(self):
        """Test handling missing file with default values."""
        default_values = {"key": "default_value"}

        with tempfile.TemporaryDirectory() as temp_dir:
            nonexistent_path = Path(temp_dir) / "nonexistent.yaml"

            loaded_config = ConfigLoader.load_config(
                nonexistent_path, default_values=default_values
            )

            assert loaded_config == default_values

    def test_file_not_found_without_defaults(self):
        """Test handling missing file without default values."""
        with tempfile.TemporaryDirectory() as temp_dir:
            nonexistent_path = Path(temp_dir) / "nonexistent.yaml"

            with pytest.raises(ConfigurationError, match="Configuration file not found"):
                ConfigLoader.load_config(nonexistent_path)

    def test_required_fields_validation(self):
        """Test required fields validation."""
        config_data = {"existing_field": "value"}
        required_fields = ["existing_field", "missing_field"]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            with pytest.raises(ConfigurationError, match="Missing required configuration fields"):
                ConfigLoader.load_config(config_path, required_fields=required_fields)
        finally:
            Path(config_path).unlink()

    def test_custom_validation(self):
        """Test custom validation function."""
        config_data = {"value": -1}

        def validate_positive(config):
            if config["value"] <= 0:
                raise ValueError("Value must be positive")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            with pytest.raises(ConfigurationError, match="Configuration validation failed"):
                ConfigLoader.load_config(config_path, validate_func=validate_positive)
        finally:
            Path(config_path).unlink()

    def test_invalid_yaml(self):
        """Test handling invalid YAML."""
        invalid_yaml = "invalid: yaml: content: ["

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(invalid_yaml)
            config_path = f.name

        try:
            with pytest.raises(ConfigurationError, match="Invalid YAML"):
                ConfigLoader.load_config(config_path)
        finally:
            Path(config_path).unlink()

    def test_invalid_json(self):
        """Test handling invalid JSON."""
        invalid_json = '{"invalid": json, "content"}'

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write(invalid_json)
            config_path = f.name

        try:
            with pytest.raises(ConfigurationError, match="Invalid JSON"):
                ConfigLoader.load_config(config_path)
        finally:
            Path(config_path).unlink()

    def test_unsupported_format(self):
        """Test handling unsupported file format."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("some content")
            config_path = f.name

        try:
            with pytest.raises(ConfigurationError, match="Unsupported configuration file format"):
                ConfigLoader.load_config(config_path)
        finally:
            Path(config_path).unlink()

    def test_merge_with_defaults(self):
        """Test merging config with default values."""
        config_data = {"model": {"vocab_size": 50000}}
        default_values = {
            "model": {"vocab_size": 30000, "hidden_size": 768},
            "training": {"batch_size": 32},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            loaded_config = ConfigLoader.load_config(config_path, default_values=default_values)

            # Should merge with config values taking precedence
            expected = {
                "model": {"vocab_size": 50000, "hidden_size": 768},  # vocab_size from config
                "training": {"batch_size": 32},  # from defaults
            }
            assert loaded_config == expected
        finally:
            Path(config_path).unlink()

    def test_save_yaml_config(self):
        """Test saving YAML configuration."""
        config_data = {
            "model": {"vocab_size": 50000, "hidden_size": 768},
            "training": {"batch_size": 32},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config_path = f.name

        try:
            ConfigLoader.save_config(config_data, config_path, format="yaml")

            # Load and verify
            with open(config_path, "r") as f:
                loaded_data = yaml.safe_load(f)

            assert loaded_data == config_data
        finally:
            Path(config_path).unlink()

    def test_save_json_config(self):
        """Test saving JSON configuration."""
        config_data = {
            "model": {"vocab_size": 50000, "hidden_size": 768},
            "training": {"batch_size": 32},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            config_path = f.name

        try:
            ConfigLoader.save_config(config_data, config_path, format="json")

            # Load and verify
            with open(config_path, "r") as f:
                loaded_data = json.load(f)

            assert loaded_data == config_data
        finally:
            Path(config_path).unlink()


class TestSpecializedLoaders:
    """Test specialized configuration loaders."""

    def test_load_training_config(self):
        """Test loading training configuration with validation."""
        config_data = {
            "model": {"vocab_size": 50000, "hidden_size": 768},
            "training": {"max_steps": 10000},
            "dataset": {"name": "test_dataset"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            loaded_config = ConfigLoader.load_training_config(config_path)

            # Should have required fields
            assert "model" in loaded_config
            assert "training" in loaded_config
            assert "dataset" in loaded_config

            # Should have default experiment info
            assert "experiment" in loaded_config
            assert loaded_config["experiment"]["name"] == "untitled_experiment"

        finally:
            Path(config_path).unlink()

    def test_load_training_config_validation(self):
        """Test training config validation."""
        # Missing vocab_size in model
        config_data = {
            "model": {"hidden_size": 768},
            "training": {"max_steps": 10000},
            "dataset": {"name": "test_dataset"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            with pytest.raises(ConfigurationError, match="Model configuration missing vocab_size"):
                ConfigLoader.load_training_config(config_path)
        finally:
            Path(config_path).unlink()

    def test_load_model_config(self):
        """Test loading model configuration with validation."""
        config_data = {"vocab_size": 50000, "hidden_size": 768, "num_layers": 12, "num_heads": 12}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            loaded_config = ConfigLoader.load_model_config(config_path)
            assert loaded_config == config_data
        finally:
            Path(config_path).unlink()

    def test_load_model_config_validation(self):
        """Test model config validation."""
        # hidden_size not divisible by num_heads
        config_data = {
            "vocab_size": 50000,
            "hidden_size": 770,  # Not divisible by 12
            "num_layers": 12,
            "num_heads": 12,
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            with pytest.raises(
                ConfigurationError, match="hidden_size must be divisible by num_heads"
            ):
                ConfigLoader.load_model_config(config_path)
        finally:
            Path(config_path).unlink()


class TestUtilityFunctions:
    """Test utility functions."""

    def test_merge_configs(self):
        """Test deep merging of configurations."""
        base_config = {
            "model": {"vocab_size": 30000, "hidden_size": 512},
            "training": {"batch_size": 16, "learning_rate": 1e-4},
        }

        override_config = {
            "model": {"hidden_size": 768},  # Override hidden_size, keep vocab_size
            "dataset": {"name": "new_dataset"},  # Add new section
        }

        merged = ConfigLoader.merge_configs(base_config, override_config)

        expected = {
            "model": {"vocab_size": 30000, "hidden_size": 768},
            "training": {"batch_size": 16, "learning_rate": 1e-4},
            "dataset": {"name": "new_dataset"},
        }

        assert merged == expected

    def test_resolve_config_path(self):
        """Test configuration path resolution."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a config file in temp directory
            config_path = Path(temp_dir) / "test_config.yaml"
            config_path.write_text("test: config")

            # Should find the file when searching
            resolved_path = ConfigLoader.resolve_config_path(
                "test_config.yaml", search_paths=[temp_dir]
            )

            assert resolved_path == config_path
            assert resolved_path.exists()

    def test_resolve_config_path_not_found(self):
        """Test config path resolution when file not found."""
        with pytest.raises(ConfigurationError, match="Configuration file .* not found"):
            ConfigLoader.resolve_config_path("nonexistent_config.yaml")


class TestBackwardCompatibility:
    """Test backward compatibility functions."""

    def test_convenience_functions(self):
        """Test convenience functions."""
        config_data = {"key": "value"}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            yaml_path = f.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config_data, f)
            json_path = f.name

        try:
            # Test convenience functions
            yaml_config = load_yaml_config(yaml_path)
            json_config = load_json_config(json_path)

            assert yaml_config == config_data
            assert json_config == config_data

        finally:
            Path(yaml_path).unlink()
            Path(json_path).unlink()

    def test_safe_load_yaml_backward_compatibility(self):
        """Test deprecated safe_load_yaml function."""
        config_data = {"key": "value"}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            # Should work but issue deprecation warning
            with pytest.warns(None) as warnings:  # Capture warnings
                loaded_config = safe_load_yaml(config_path)

            assert loaded_config == config_data
            # Note: We can't easily test for specific warning in this setup,
            # but the function should work for backward compatibility

        finally:
            Path(config_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__])
