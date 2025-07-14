"""
Test cases for the training script functionality.
Updated for new SEDDTrainer architecture.
"""

import pytest
from pathlib import Path
import torch

from src.training.trainer import SEDDTrainer


class TestSEDDTrainer:
    """Test cases for SEDD model trainer."""

    def test_trainer_imports(self):
        """Test that SEDDTrainer can be imported."""
        # This verifies the basic import works
        assert SEDDTrainer is not None

    def test_architecture_components(self):
        """Test that new SEDDTrainer architecture components can be imported."""
        # Import validation for strategy pattern
        from src.training.strategies import LocalStrategy
        from src.config import TrainingConfigComplete
        
        assert LocalStrategy is not None
        assert TrainingConfigComplete is not None
        
        # This confirms the new architecture is properly set up