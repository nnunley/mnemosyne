#!/usr/bin/env python3
"""
Universal SEDD Training Script.

Single script that replaces 16+ training scripts using strategy pattern.
Supports both local and distributed Ray training with unified configuration.

Usage:
    # Local training (single device)
    python train.py --mode=local --config=configs/dev_quick.yaml

    # Ray distributed training
    python train.py --mode=ray --config=configs/production_7hr.yaml

    # Quick test run
    python train.py --mode=local --config=configs/smoke_test.yaml --steps=100
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from src.config.training_config import validate_and_load_config
from src.training.strategies import create_strategy
from src.training.trainer import SEDDTrainer

# Setup monitoring environment variables
os.environ["MLFLOW_TRACKING_URI"] = os.environ.get(
    "MLFLOW_TRACKING_URI", "http://mlflow-server.mlflow.svc.cluster.local:5000"
)
os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.environ.get(
    "MLFLOW_S3_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
)
os.environ["AWS_ACCESS_KEY_ID"] = os.environ.get("AWS_ACCESS_KEY_ID", "any")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.environ.get("AWS_SECRET_ACCESS_KEY", "any")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def setup_ray_environment(config):
    """Setup Ray environment for distributed training."""
    try:
        import ray

        # Check if already initialized
        if ray.is_initialized():
            logger.info("✅ Ray already initialized")
        else:
            # Try environment variable first, then config
            ray_address = os.environ.get("RAY_ADDRESS", config.ray.address)

            # If address is "auto", try to detect from K8s service
            if ray_address == "auto":
                ray_address = "ray://sedd-ray-cluster-head-svc:10001"

            logger.info(f"🔗 Connecting to Ray cluster: {ray_address}")
            ray.init(address=ray_address)

        # Show cluster resources
        resources = ray.cluster_resources()
        logger.info(f"📊 Ray cluster resources: {resources}")

        # Verify GPU availability if configured
        if config.distributed.use_gpu:
            gpus = resources.get("GPU", 0)
            if gpus == 0:
                logger.warning("⚠️ GPU training requested but no GPUs found in cluster")
            else:
                logger.info(f"🔥 Found {gpus} GPUs in Ray cluster")

        return True

    except Exception as e:
        logger.error(f"❌ Failed to connect to Ray cluster: {e}")
        # Try alternative addresses
        alt_addresses = [
            "ray://sedd-ray-cluster-head-svc.ray-cluster.svc.cluster.local:10001",
            "ray://<gpu-host>:31001",
            os.environ.get("RAY_ADDRESS", None),
        ]

        for addr in alt_addresses:
            if addr:
                try:
                    logger.info(f"🔄 Trying alternative address: {addr}")
                    ray.init(address=addr)
                    return True
                except:
                    continue

        return False


def run_local_training(config):
    """Run training locally using LocalStrategy."""
    from src.training.strategies import LocalStrategy

    logger.info("🏠 Starting local training")

    # Create trainer with local strategy
    strategy = LocalStrategy()
    trainer = SEDDTrainer(strategy, config)

    # Run training
    result = trainer.train()

    logger.info(f"✅ Local training complete: {result}")
    return result


def run_ray_training(config):
    """Run distributed training using Ray."""
    import ray
    from ray import train
    from ray.train import ScalingConfig
    from ray.train.torch import TorchTrainer

    def train_worker(config_dict):
        """Training function that runs on each Ray worker."""
        # Reconstruct config from dict
        from src.config.training_config import TrainingConfigComplete
        from src.training.strategies import RayStrategy
        from src.training.trainer import SEDDTrainer

        config = TrainingConfigComplete(**config_dict)
        strategy = RayStrategy()
        trainer = SEDDTrainer(strategy, config)

        # Run training
        result = trainer.train()
        return result

    logger.info("☁️ Starting Ray distributed training")

    # Create scaling configuration
    scaling_config = ScalingConfig(
        num_workers=config.distributed.num_workers,
        use_gpu=config.distributed.use_gpu,
        resources_per_worker=config.distributed.resources_per_worker,
    )

    # Create trainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_worker,
        train_loop_config=config.to_dict(),
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            name=config.experiment.name,
            storage_path=str(config.checkpoint.save_dir),
            checkpoint_config=train.CheckpointConfig(
                num_to_keep=config.checkpoint.keep_last_n,
            ),
        ),
    )

    # Start training
    logger.info("🎯 Starting distributed training...")
    result = trainer.fit()

    logger.info(f"✅ Ray training complete: {result.metrics}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Universal SEDD Training Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick local test
  python train.py --mode=local --config=configs/smoke_test.yaml

  # Local development
  python train.py --mode=local --config=configs/dev_quick.yaml

  # Production Ray training
  python train.py --mode=ray --config=configs/production_7hr.yaml

  # Override training steps
  python train.py --mode=local --config=configs/dev_quick.yaml --steps=500
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["local", "ray"],
        help="Training execution mode",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration file",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="Override max training steps",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test mode (reduces steps and logging)",
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        help="Ray cluster address (overrides config)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    # Set debug logging
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load and validate configuration
    logger.info(f"🔧 Loading configuration from {args.config}")
    try:
        config = validate_and_load_config(Path(args.config))
        logger.info("✅ Configuration validated successfully")
    except Exception as e:
        logger.error(f"❌ Configuration validation failed: {e}")
        return 1

    # Apply command line overrides
    if args.steps:
        config.training.max_steps = args.steps
        logger.info(f"⚡ Override: max_steps = {args.steps}")

    if args.quick:
        config.training.max_steps = min(100, config.training.max_steps)
        config.training.log_every = 10
        config.training.save_every = 50
        logger.info("🚀 Quick mode: reduced steps and frequent logging")

    if args.ray_address:
        config.ray.address = args.ray_address
        logger.info(f"🔗 Override: ray_address = {args.ray_address}")

    # Display training configuration
    logger.info("=" * 60)
    logger.info(f"🚀 Universal SEDD Training")
    logger.info(f"📊 Experiment: {config.experiment.name}")
    logger.info(f"🔧 Model: {config.model.type}")
    logger.info(f"📚 Dataset: {config.dataset.name}")
    logger.info(f"🎯 Training Steps: {config.training.max_steps}")
    logger.info(f"⚙️ Execution Mode: {args.mode}")

    if args.mode == "ray":
        logger.info(f"☁️ Ray Cluster: {config.ray.address}")
        logger.info(f"👥 Workers: {config.distributed.num_workers}")
        logger.info(f"🔥 GPU: {config.distributed.use_gpu}")

    logger.info("=" * 60)

    # Create necessary directories
    config.checkpoint.save_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    config_save_path = config.checkpoint.save_dir / "training_config.yaml"
    config.to_yaml(config_save_path)
    logger.info(f"💾 Configuration saved to {config_save_path}")

    try:
        # Execute training based on mode
        if args.mode == "local":
            result = run_local_training(config)
        elif args.mode == "ray":
            # Setup Ray environment
            if not setup_ray_environment(config):
                return 1
            result = run_ray_training(config)

        logger.info("🎉 Training completed successfully!")

        # Display monitoring dashboards
        logger.info("\n📊 Check your metrics at:")
        logger.info(f"  - Ray Dashboard: http://<gpu-host>:31265")
        logger.info(f"  - MLflow: http://<gpu-host>:30500")
        logger.info(f"  - Grafana: http://<gpu-host>:30030")
        if os.environ.get("WANDB_API_KEY"):
            logger.info(f"  - Weights & Biases: https://wandb.ai/")

        return 0

    except KeyboardInterrupt:
        logger.info("⏹️ Training interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"💥 Training failed: {e}")
        if args.debug:
            import traceback

            traceback.print_exc()
        return 1
    finally:
        # Cleanup Ray if needed
        if args.mode == "ray":
            try:
                import ray

                ray.shutdown()
                logger.info("🔌 Ray connection closed")
            except:
                pass


if __name__ == "__main__":
    sys.exit(main())
