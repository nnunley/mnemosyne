"""
Centralized configuration loading utilities.

This module provides a unified interface for loading configuration files
with proper error handling, validation, and support for multiple formats.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

logger = logging.getLogger(__name__)


class ConfigurationError(Exception):
    """Exception raised for configuration-related errors."""

    pass


class ConfigLoader:
    """Centralized configuration loader with error handling and validation."""

    @staticmethod
    def load_config(
        config_path: Union[str, Path],
        required_fields: Optional[list] = None,
        default_values: Optional[Dict[str, Any]] = None,
        validate_func: Optional[callable] = None,
    ) -> Dict[str, Any]:
        """
        Load configuration from file with comprehensive error handling.

        Args:
            config_path: Path to configuration file
            required_fields: List of required configuration fields
            default_values: Default values to merge with loaded config
            validate_func: Optional validation function that takes config dict

        Returns:
            Dictionary containing configuration data

        Raises:
            ConfigurationError: If loading or validation fails
        """
        config_path = Path(config_path)

        # Check if file exists
        if not config_path.exists():
            if default_values:
                logger.warning(f"Config file {config_path} not found, using defaults")
                return default_values.copy()
            else:
                raise ConfigurationError(f"Configuration file not found: {config_path}")

        # Load configuration based on file extension
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                if config_path.suffix.lower() in [".yaml", ".yml"]:
                    config = yaml.safe_load(f)
                elif config_path.suffix.lower() == ".json":
                    config = json.load(f)
                else:
                    raise ConfigurationError(
                        f"Unsupported configuration file format: {config_path.suffix}. "
                        "Supported formats: .yaml, .yml, .json"
                    )
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Invalid YAML in {config_path}: {e}")
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Invalid JSON in {config_path}: {e}")
        except Exception as e:
            raise ConfigurationError(f"Error reading {config_path}: {e}")

        # Handle empty or None config
        if config is None:
            config = {}

        # Merge with default values
        if default_values:
            merged_config = default_values.copy()
            merged_config.update(config)
            config = merged_config

        # Validate required fields
        if required_fields:
            missing_fields = [field for field in required_fields if field not in config]
            if missing_fields:
                raise ConfigurationError(
                    f"Missing required configuration fields in {config_path}: "
                    f"{', '.join(missing_fields)}"
                )

        # Run custom validation if provided
        if validate_func:
            try:
                validate_func(config)
            except Exception as e:
                raise ConfigurationError(f"Configuration validation failed: {e}")

        logger.info(f"✅ Successfully loaded configuration from {config_path}")
        return config

    @staticmethod
    def save_config(
        config: Dict[str, Any], config_path: Union[str, Path], format: str = "yaml"
    ) -> None:
        """
        Save configuration to file.

        Args:
            config: Configuration dictionary to save
            config_path: Path where to save configuration
            format: Output format ('yaml', 'json')

        Raises:
            ConfigurationError: If saving fails
        """
        config_path = Path(config_path)

        # Create directory if it doesn't exist
        config_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(config_path, "w", encoding="utf-8") as f:
                if format.lower() in ["yaml", "yml"]:
                    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
                elif format.lower() == "json":
                    json.dump(config, f, indent=2, sort_keys=False)
                else:
                    raise ConfigurationError(f"Unsupported format: {format}")

            logger.info(f"✅ Configuration saved to {config_path}")

        except Exception as e:
            raise ConfigurationError(f"Error saving configuration to {config_path}: {e}")

    @staticmethod
    def load_training_config(config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load training configuration with common validation.

        Args:
            config_path: Path to training configuration file

        Returns:
            Training configuration dictionary
        """
        required_fields = ["model", "training", "dataset"]
        default_values = {
            "experiment": {
                "name": "untitled_experiment",
                "version": "1.0.0",
                "description": "No description provided",
            },
            "logging": {"level": "INFO", "log_every": 100},
        }

        def validate_training_config(config: Dict[str, Any]) -> None:
            """Validate training-specific configuration."""
            # Check that model has required parameters
            model_config = config.get("model", {})
            if not model_config.get("vocab_size"):
                raise ConfigurationError("Model configuration missing vocab_size")

            # Check that training has required parameters
            training_config = config.get("training", {})
            if not training_config.get("max_steps"):
                raise ConfigurationError("Training configuration missing max_steps")

            # Validate dataset configuration
            dataset_config = config.get("dataset", {})
            if not dataset_config.get("name"):
                raise ConfigurationError("Dataset configuration missing name")

        return ConfigLoader.load_config(
            config_path=config_path,
            required_fields=required_fields,
            default_values=default_values,
            validate_func=validate_training_config,
        )

    @staticmethod
    def load_model_config(config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load model configuration with validation.

        Args:
            config_path: Path to model configuration file

        Returns:
            Model configuration dictionary
        """
        required_fields = ["vocab_size", "hidden_size", "num_layers", "num_heads"]

        def validate_model_config(config: Dict[str, Any]) -> None:
            """Validate model-specific configuration."""
            if config["hidden_size"] % config["num_heads"] != 0:
                raise ConfigurationError("hidden_size must be divisible by num_heads")

            if config["vocab_size"] <= 0:
                raise ConfigurationError("vocab_size must be positive")

        return ConfigLoader.load_config(
            config_path=config_path,
            required_fields=required_fields,
            validate_func=validate_model_config,
        )

    @staticmethod
    def merge_configs(
        base_config: Dict[str, Any], override_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Deep merge two configuration dictionaries.

        Args:
            base_config: Base configuration
            override_config: Configuration to merge on top

        Returns:
            Merged configuration dictionary
        """

        def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
            """Recursively merge dictionaries."""
            result = base.copy()

            for key, value in override.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value

            return result

        return deep_merge(base_config, override_config)

    @staticmethod
    def resolve_config_path(
        config_path: Union[str, Path], search_paths: Optional[list] = None
    ) -> Path:
        """
        Resolve configuration file path by searching common locations.

        Args:
            config_path: Base configuration path
            search_paths: Additional paths to search

        Returns:
            Resolved Path object

        Raises:
            ConfigurationError: If file not found in any search path
        """
        config_path = Path(config_path)

        # If absolute path exists, return it
        if config_path.is_absolute() and config_path.exists():
            return config_path

        # Define default search paths
        default_search_paths = [
            Path.cwd(),
            Path.cwd() / "configs",
            Path.cwd() / "config",
            Path(__file__).parent.parent.parent / "configs",
        ]

        # Add custom search paths
        if search_paths:
            default_search_paths.extend([Path(p) for p in search_paths])

        # Search for the file
        for search_path in default_search_paths:
            candidate = search_path / config_path
            if candidate.exists():
                return candidate

        raise ConfigurationError(
            f"Configuration file '{config_path}' not found in any of the search paths: "
            f"{[str(p) for p in default_search_paths]}"
        )


# Convenience functions for common use cases
def load_yaml_config(config_path: Union[str, Path], **kwargs) -> Dict[str, Any]:
    """Convenience function to load YAML configuration."""
    return ConfigLoader.load_config(config_path, **kwargs)


def load_json_config(config_path: Union[str, Path], **kwargs) -> Dict[str, Any]:
    """Convenience function to load JSON configuration."""
    return ConfigLoader.load_config(config_path, **kwargs)


def load_training_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Convenience function to load training configuration."""
    return ConfigLoader.load_training_config(config_path)


def load_model_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Convenience function to load model configuration."""
    return ConfigLoader.load_model_config(config_path)


# Backward compatibility - these functions match the old patterns
def safe_load_yaml(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Backward compatibility function that matches old yaml.safe_load pattern.

    DEPRECATED: Use ConfigLoader.load_config() for better error handling.
    """
    logger.warning(
        "safe_load_yaml is deprecated. Use ConfigLoader.load_config() for better error handling."
    )

    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise ConfigurationError(f"Error loading {config_path}: {e}")
