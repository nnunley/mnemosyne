#!/usr/bin/env python3
"""
Run staged training with the MultiStageTrainer.
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import ray

from src.config.training_config import validate_and_load_config
from src.training.staged_trainer import MultiStageTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main training function."""
    logger.info("🚀 Starting Multi-Stage Training...")

    # Configuration paths
    config_path = Path("configs/staged_training_dev.yaml")

    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        return 1

    try:
        # Load and validate configuration
        logger.info(f"📝 Loading configuration from {config_path}")
        config = validate_and_load_config(config_path)
        logger.info(f"✅ Configuration loaded successfully")

        # Initialize Ray cluster connection
        ray_address = config.ray.address
        logger.info(f"🔗 Connecting to Ray cluster at {ray_address}")

        if ray_address == "auto":
            ray.init()
        else:
            ray.init(address=ray_address)

        logger.info(f"✅ Connected to Ray cluster")
        logger.info(f"📊 Ray cluster status: {ray.cluster_resources()}")

        # Create MultiStageTrainer
        logger.info("🏗️  Initializing MultiStageTrainer")
        trainer = MultiStageTrainer(config_path=config_path, model_config=config)

        # Check available stages
        stages = list(config.training_stages.keys()) if config.training_stages else []
        logger.info(f"📋 Available training stages: {stages}")

        if not stages:
            logger.warning("⚠️  No training stages found in configuration")
            logger.info("🔄 Will use default stages")

        # Start multi-stage training
        logger.info("🎯 Starting multi-stage training...")
        result = trainer.train_all_stages()

        logger.info(f"✅ Training completed successfully!")
        logger.info(f"📊 Results: {result}")

        # Perform model merging if configured
        if config.model_merging and config.model_merging.enabled:
            logger.info("🔄 Starting ByteDance model merging...")
            merge_config = config.model_merging.dict()
            merged_path = trainer.merge_checkpoints(merge_config)

            if merged_path:
                logger.info(f"✅ Model merging completed: {merged_path}")
            else:
                logger.warning("⚠️  Model merging skipped or failed")

        logger.info("🎉 All training stages completed successfully!")
        return 0

    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback

        traceback.print_exc()
        return 1

    finally:
        # Cleanup Ray connection
        try:
            ray.shutdown()
            logger.info("🔌 Ray connection closed")
        except:
            pass


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
