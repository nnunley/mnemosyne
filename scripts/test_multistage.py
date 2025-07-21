#!/usr/bin/env python3
"""
Test script for multi-stage training integration.
"""

import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

from src.training.staged_trainer import MultiStageTrainer
from src.config.training_config import validate_and_load_config


def test_multistage_detection():
    """Test that multi-stage training is detected correctly."""
    
    # Test with stage1_smollm_schedule config
    config_path = PROJECT_ROOT / "configs" / "stage1_smollm_schedule.yaml.j2"
    
    if not config_path.exists():
        print(f"❌ Config template not found: {config_path}")
        return
    
    # Render the template first
    from train import render_config_template
    rendered_config = render_config_template(config_path, "development")
    
    # Load the configuration
    config = validate_and_load_config(rendered_config)
    
    # Debug: check what attributes the config has
    print(f"📋 Config attributes: {[attr for attr in dir(config) if not attr.startswith('_')]}")
    
    # Check for multi-stage indicators
    has_training_stages = (hasattr(config, 'training_stages') and 
                          getattr(config, 'training_stages', None) is not None)
    is_smollm_schedule = 'smollm_schedule' in config.experiment.name.lower()
    
    # Also check if training_stages exists in the raw config dict
    import yaml
    with open(rendered_config, 'r') as f:
        raw_config = yaml.safe_load(f)
    has_training_stages_raw = 'training_stages' in raw_config
    print(f"🔍 Raw config has training_stages: {has_training_stages_raw}")
    
    print(f"📊 Configuration: {config.experiment.name}")
    print(f"🔍 Has training_stages: {has_training_stages}")
    print(f"🔍 Is SmolLM schedule: {is_smollm_schedule}")
    print(f"🔍 Multi-stage detected: {has_training_stages or is_smollm_schedule}")
    
    if has_training_stages or is_smollm_schedule:
        print("✅ Multi-stage training will be used")
        
        # Test creating the trainer (without actually running training)
        try:
            trainer = MultiStageTrainer(
                config_path=str(rendered_config),
                model_config=config
            )
            print("✅ MultiStageTrainer created successfully")
            
            # Check available stages
            stages = list(trainer.stages_config.get("training_stages", {}).keys())
            print(f"📚 Available stages: {stages}")
            
        except Exception as e:
            print(f"❌ Error creating MultiStageTrainer: {e}")
    else:
        print("ℹ️ Single-stage training will be used")


if __name__ == "__main__":
    test_multistage_detection()