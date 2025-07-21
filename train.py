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
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from jinja2 import Template

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from src.config.training_config import validate_and_load_config
from src.training.staged_trainer import MultiStageTrainer
from src.training.strategies import create_strategy
from src.training.trainer import SEDDTrainer

# Setup monitoring environment variables
# Use external endpoint for development, internal for production
if os.environ.get("KUBERNETES_SERVICE_HOST"):
    # Running in Kubernetes
    os.environ["MLFLOW_TRACKING_URI"] = os.environ.get(
        "MLFLOW_TRACKING_URI", "http://mlflow-server.mlflow.svc.cluster.local:5000"
    )
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.environ.get(
        "MLFLOW_S3_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
    )
else:
    # Running locally - use external endpoints
    os.environ["MLFLOW_TRACKING_URI"] = os.environ.get(
        "MLFLOW_TRACKING_URI", "http://<gpu-host>:30500"
    )
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.environ.get(
        "MLFLOW_S3_ENDPOINT_URL", "http://<gpu-host>:30333"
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
                ray_address = "ray://sedd-ray-cluster-head-svc.ray-cluster.svc.cluster.local:10001"

            # Convert HTTP dashboard address to Ray client address
            if ray_address.startswith("http://"):
                # Extract host and try to use Ray client port
                host = ray_address.replace("http://", "").split(":")[0]
                ray_address = f"ray://{host}:31010"
                logger.info(f"📡 Converted HTTP address to Ray client address: {ray_address}")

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
            "ray://sedd-ray-gpu-head-svc.ray-cluster.svc.cluster.local:10001",
            "ray://<gpu-host>:31010",  # Updated to correct NodePort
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

    # Check if this is a multi-stage training configuration
    has_training_stages = (
        hasattr(config, "training_stages") and getattr(config, "training_stages", None) is not None
    )
    is_smollm_schedule = "smollm_schedule" in config.experiment.name.lower()

    if has_training_stages or is_smollm_schedule:
        logger.info("📚 Multi-stage training detected - using MultiStageTrainer")

        # For multi-stage training, save the full config including training_stages
        config_save_path = config.checkpoint.save_dir / "multi_stage_config.yaml"
        config.to_yaml(config_save_path)

        # Create multi-stage trainer
        trainer = MultiStageTrainer(config_path=str(config_save_path), model_config=config)

        # Run all stages in sequence
        result = trainer.train_all_stages()

        # Merge final checkpoints if enabled
        if hasattr(config, "model_merging") and config.model_merging.get("enabled", False):
            logger.info("🔄 Merging final checkpoints...")
            trainer.merge_checkpoints(config.model_merging)

        logger.info(f"✅ Multi-stage training complete: {result}")
        return result
    else:
        # Single-stage training with existing SEDDTrainer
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
        from src.training.staged_trainer import MultiStageTrainer
        from src.training.strategies import RayStrategy
        from src.training.trainer import SEDDTrainer

        config = TrainingConfigComplete(**config_dict)

        # Check if this is a multi-stage training configuration
        has_training_stages = (
            hasattr(config, "training_stages")
            and getattr(config, "training_stages", None) is not None
        )
        is_smollm_schedule = "smollm_schedule" in config.experiment.name.lower()

        if has_training_stages or is_smollm_schedule:
            logger.info("📚 Multi-stage Ray training detected - using MultiStageTrainer")

            # For multi-stage training, save the full config including training_stages
            config_save_path = config.checkpoint.save_dir / "multi_stage_config.yaml"
            config.to_yaml(config_save_path)

            # Create multi-stage trainer
            trainer = MultiStageTrainer(config_path=str(config_save_path), model_config=config)

            # Run all stages in sequence
            result = trainer.train_all_stages()

            # Merge final checkpoints if enabled
            if hasattr(config, "model_merging") and config.model_merging.get("enabled", False):
                logger.info("🔄 Merging final checkpoints...")
                trainer.merge_checkpoints(config.model_merging)

            return result
        else:
            # Single-stage training with existing SEDDTrainer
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


def render_config_template(template_path: Path, environment: str = "development") -> Path:
    """
    Render a Jinja2 configuration template with environment-specific values.

    Args:
        template_path: Path to .j2 template file
        environment: Environment name (development, staging, production)

    Returns:
        Path to rendered configuration file
    """
    logger.info(f"🎨 Rendering configuration template: {template_path}")

    # Load template
    with open(template_path, "r") as f:
        template = Template(f.read())

    # Prepare context based on environment
    context = {
        "timestamp": datetime.now().isoformat(),
        "environment": environment,
        "experiment_name": f"stage1_sedd_{environment}",
        "ray_address": os.environ.get("RAY_ADDRESS", "auto"),
        "working_dir": ".",
        "dataset_name": "smollm",  # Prioritizing SmolLM as requested
        "max_samples": 1000000 if environment == "production" else 10000,
        "use_gpu": torch.cuda.is_available(),
        "num_workers": torch.cuda.device_count() if torch.cuda.is_available() else 1,
        "batch_size": 8 if torch.cuda.is_available() else 4,
        "max_steps": 50000 if environment == "production" else 1000,
        "use_fp16": torch.cuda.is_available(),
        "mlflow_uri": os.environ.get("MLFLOW_TRACKING_URI", "http://<gpu-host>:30500"),
        "s3_endpoint": os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://<gpu-host>:30333"),
        "s3_bucket": os.environ.get("S3_BUCKET", "sedd-checkpoints"),
        "checkpoint_dir": os.environ.get(
            "CHECKPOINT_DIR",
            "/fast/checkpoints/stage1_smollm"
            if environment == "cluster"
            else "s3://sedd-checkpoints/stage1_smollm",
        ),
        "cache_dir": os.environ.get(
            "HF_HOME",
            "/fast/huggingface_cache"
            if environment == "cluster"
            else os.path.expanduser("~/.cache/huggingface"),
        ),
    }

    # Add SmolLM3 training schedule parameters
    if "smollm_schedule" in str(template_path):
        context.update(
            {
                # Stage 1: Foundation (100B tokens)
                "stage1_tokens": 100_000_000_000 if environment == "production" else 1_000_000_000,
                "stage1_context": 2048,
                "stage1_batch_size": 16 if torch.cuda.is_available() else 4,
                "stage1_lr": 5e-4,
                "stage1_warmup": 2000 if environment == "production" else 200,
                # Stage 2: Refinement (50B tokens)
                "stage2_tokens": 50_000_000_000 if environment == "production" else 500_000_000,
                "stage2_context": 4096,
                "stage2_batch_size": 8 if torch.cuda.is_available() else 2,
                "stage2_lr": 4e-4,
                # Stage 3: Specialization (20B tokens)
                "stage3_tokens": 20_000_000_000 if environment == "production" else 200_000_000,
                "stage3_context": 8192,
                "stage3_batch_size": 4 if torch.cuda.is_available() else 1,
                "stage3_lr": 1e-4,
                # ByteDance model merging
                "enable_merging": True,
                "merge_lr1": 5e-4,
                "merge_lr2": 4e-4,
                "merge_lr3": 3e-4,
                "ema_decay": 0.9999,
                # Mercury parallel generation (Stage 3)
                "use_parallel_generation": False,  # Enable in Stage 3
                "mercury_parallel_steps": 8,
                "mercury_levels": 3,
                "mercury_cache": True,
                "mercury_compression": 0.5,
                "mercury_batch_parallel": True,
                "mercury_speculative": 4,
                # Total training tokens
                "total_tokens": 170_000_000_000 if environment == "production" else 1_700_000_000,
            }
        )

    # Add cluster-specific settings if running in Kubernetes
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        context.update(
            {
                "environment": "cluster",
                "mlflow_uri": "http://mlflow-server.mlflow.svc.cluster.local:5000",
                "s3_endpoint": "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333",
                "ray_address": "ray://sedd-ray-cluster-head-svc.ray-cluster.svc.cluster.local:10001",
                "use_gpu": True,  # Force GPU usage in cluster
                "num_workers": 1,  # Set to 1 for cluster
                "cpu_per_worker": 7,  # Fixed: Reduced from 8 to avoid placement group issues
            }
        )
    elif environment == "cluster":
        # When deploying to cluster from local machine
        context.update(
            {
                "use_gpu": True,  # Force GPU usage in cluster
                "num_workers": 1,  # Set to 1 for cluster
                "cpu_per_worker": 7,  # Fixed: Reduced from 8 to avoid placement group issues
            }
        )

    # Render template
    rendered = template.render(**context)

    # Save rendered config
    output_path = template_path.parent / template_path.stem  # Remove .j2 extension
    with open(output_path, "w") as f:
        f.write(rendered)

    logger.info(f"✅ Rendered configuration saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Universal SEDD Training Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick local test
  python train.py --mode=local --config=configs/smoke_test_config.yaml

  # Stage 1 training with template (recommended)
  python train.py --mode=local --config=configs/stage1_minimal.yaml.j2 --environment=development
  python train.py --mode=ray --config=configs/stage1_minimal.yaml.j2 --environment=cluster

  # Production Ray training
  python train.py --mode=ray --config=configs/sedd_exercism_production.yaml

  # Override training steps
  python train.py --mode=local --config=configs/smoke_test_config.yaml --steps=500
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
        help="Path to configuration file (supports .yaml or .yaml.j2)",
    )
    parser.add_argument(
        "--environment",
        type=str,
        default="development",
        choices=["development", "staging", "production", "cluster"],
        help="Environment for template rendering",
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

    # Handle configuration loading
    config_path = Path(args.config)

    # Check if template needs rendering
    if config_path.suffix == ".j2":
        logger.info(f"🎨 Configuration template detected: {config_path}")
        config_path = render_config_template(config_path, args.environment)
    elif not config_path.exists():
        # Try to find a template version
        template_path = config_path.parent / f"{config_path.name}.j2"
        if template_path.exists():
            logger.info(f"🎨 Found template: {template_path}")
            config_path = render_config_template(template_path, args.environment)

    # Load and validate configuration
    logger.info(f"🔧 Loading configuration from {config_path}")
    try:
        config = validate_and_load_config(config_path)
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

    # Stage 1 specific logging
    if "stage1" in config.experiment.name.lower():
        logger.info("📌 Stage 1 Foundation Training")
        logger.info("   Techniques: SEDD + Mercury + Titans + SmolLM3")

    # GPU detection
    if torch.cuda.is_available():
        logger.info(f"🔥 CUDA available: {torch.cuda.device_count()} GPU(s)")
        for i in range(torch.cuda.device_count()):
            logger.info(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        logger.info("⚠️ CUDA not available - will use CPU")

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
        logger.info(f"  - Ray Dashboard: http://<gpu-host>:31011")  # Updated port
        logger.info(f"  - MLflow: http://<gpu-host>:30500")
        logger.info(f"  - Grafana: http://<gpu-host>:30301")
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
