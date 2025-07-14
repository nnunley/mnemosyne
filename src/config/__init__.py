"""Configuration module for the diffusion model project."""

# Import configuration classes for backward compatibility
try:
    from .training_config import (
        ModelConfig, 
        TrainingConfig,
        DatasetConfig,
        ExperimentConfig,
        TrainingConfigComplete,
        SyntaxMaskingConfig,
        validate_and_load_config
    )
except ImportError:
    # Fallback for tests that expect old config structure
    class ModelConfig:
        pass
    
    class TrainingConfig:
        pass