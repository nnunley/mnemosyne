#!/usr/bin/env python3
"""
Quick test of the MultiStageTrainer without Ray dependencies.
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config.training_config import validate_and_load_config
from src.training.staged_trainer import MultiStageTrainer, StageConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def test_stage_config():
    """Test StageConfig creation."""
    logger.info("🧪 Testing StageConfig...")

    stage_config = StageConfig(
        name="test_stage",
        description="Test stage for framework validation",
        data_sources=[{"name": "test_dataset", "weight": 1.0, "type": "synthetic"}],
        hyperparameters={
            "batch_size": 4,
            "learning_rate": 1e-4,
            "max_steps": 10,
            "context_length": 512,
        },
        optimizations={"use_gqa": False, "gradient_checkpointing": False},
    )

    logger.info(f"✅ StageConfig created: {stage_config.name}")
    logger.info(f"   Context length: {stage_config.context_length}")
    logger.info(f"   Batch size: {stage_config.batch_size}")
    return stage_config


def test_config_loading():
    """Test configuration loading."""
    logger.info("🧪 Testing configuration loading...")

    config_path = Path("configs/staged_training_dev.yaml")

    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        return None

    try:
        config = validate_and_load_config(config_path)
        logger.info(f"✅ Configuration loaded successfully")
        logger.info(f"   Experiment: {config.experiment.name}")

        if config.training_stages:
            stages = list(config.training_stages.keys())
            logger.info(f"   Available stages: {stages}")
        else:
            logger.info("   No training stages found")

        return config

    except Exception as e:
        logger.error(f"❌ Configuration loading failed: {e}")
        return None


def test_trainer_init():
    """Test MultiStageTrainer initialization."""
    logger.info("🧪 Testing MultiStageTrainer initialization...")

    config_path = Path("configs/staged_training_dev.yaml")

    try:
        # Load config first
        config = validate_and_load_config(config_path)

        # Create trainer (without Ray)
        trainer = MultiStageTrainer(config_path=str(config_path), model_config=config)

        logger.info(f"✅ MultiStageTrainer initialized")
        logger.info(f"   Config path: {trainer.config_path}")
        logger.info(f"   Current stage: {trainer.current_stage}")
        logger.info(f"   Available checkpoints: {len(trainer.checkpoints)}")

        return trainer

    except Exception as e:
        logger.error(f"❌ MultiStageTrainer initialization failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def test_stage_dataloader():
    """Test stage dataloader creation."""
    logger.info("🧪 Testing stage dataloader creation...")

    try:
        config_path = Path("configs/staged_training_dev.yaml")
        config = validate_and_load_config(config_path)
        trainer = MultiStageTrainer(str(config_path), config)

        # Create a test stage config
        stage_config = StageConfig(
            name="test_stage",
            description="Test stage",
            data_sources=[{"name": "exercism", "weight": 1.0, "type": "code"}],
            hyperparameters={
                "batch_size": 2,
                "context_length": 256,
                "learning_rate": 1e-4,
                "max_steps": 5,
            },
            optimizations={},
        )

        # Try to create dataloader (will fallback to synthetic)
        dataloader = trainer.create_staged_dataloader(stage_config)
        logger.info(f"✅ Dataloader created successfully")
        logger.info(f"   Type: {type(dataloader)}")

        return dataloader

    except Exception as e:
        logger.error(f"❌ Dataloader creation failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def main():
    """Run all tests."""
    logger.info("🚀 Starting MultiStageTrainer Framework Tests")
    logger.info("=" * 60)

    success_count = 0
    total_tests = 4

    # Test 1: StageConfig
    stage_config = test_stage_config()
    if stage_config:
        success_count += 1

    logger.info("-" * 60)

    # Test 2: Configuration loading
    config = test_config_loading()
    if config:
        success_count += 1

    logger.info("-" * 60)

    # Test 3: Trainer initialization
    trainer = test_trainer_init()
    if trainer:
        success_count += 1

    logger.info("-" * 60)

    # Test 4: Dataloader creation
    dataloader = test_stage_dataloader()
    if dataloader:
        success_count += 1

    logger.info("=" * 60)
    logger.info(f"🎯 Test Results: {success_count}/{total_tests} tests passed")

    if success_count == total_tests:
        logger.info("✅ All tests passed! MultiStageTrainer framework is ready")
        return 0
    else:
        logger.info(f"⚠️  {total_tests - success_count} tests failed")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
