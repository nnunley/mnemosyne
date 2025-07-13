#!/usr/bin/env python3
"""
Production training script for Mnemosyne.

This script runs the full Mnemosyne training with:
- Real data from SeaweedFS (Shakespeare, WikiText, any code datasets)
- Complete model configuration (SEDD + Mercury + Memory + Efficiency + Neurosymbolic)
- Distributed training on Ray cluster
- Comprehensive monitoring (MLflow, Aim, Prometheus)
- Checkpointing and fault tolerance
"""

import argparse
import logging
import os
import time
from typing import Any, Dict, List, Optional

import aim
import mlflow
import ray
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.config.hyperparameters import get_hyperparameter_config
from src.config.mnemosyne_config import MnemosyneConfig
from src.models.mnemosyne_memory import MemoryState
from src.models.mnemosyne_model import MnemosyneWithDiffusion
from src.tracking.mlflow_enhanced import MlflowEnhancedLogger
from src.training.ray_datasets import MnemosyneDataModule
from src.training.ray_distributed_trainer import RayDistributedTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ProductionTrainer:
    """Production trainer for Mnemosyne model."""

    def __init__(
        self,
        config_name: str = "full",
        ray_address: Optional[str] = None,
        num_workers: int = 4,
        experiment_name: str = "mnemosyne_production",
        s3_endpoint: str = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333",
        s3_access_key: str = "admin",
        s3_secret_key: str = "admin_secret",
    ):
        """Initialize production trainer."""
        self.config_name = config_name
        self.num_workers = num_workers
        self.experiment_name = experiment_name

        # S3 configuration for SeaweedFS
        self.s3_config = {
            "endpoint_url": s3_endpoint,
            "aws_access_key_id": s3_access_key,
            "aws_secret_access_key": s3_secret_key,
        }

        # Initialize Ray
        if not ray.is_initialized():
            if ray_address:
                ray.init(address=ray_address)
            else:
                ray.init()

        # Load configuration
        self.config = get_hyperparameter_config(config_name)

        # Initialize trackers
        self._setup_tracking()

        # Initialize data module
        self.data_module = MnemosyneDataModule(
            bucket_name="mnemosyne-data",
            s3_config=self.s3_config,
            batch_size=self.config.training.batch_size,
            num_workers=num_workers,
        )

        logger.info(f"🚀 Production trainer initialized with config: {config_name}")
        logger.info(f"📊 Ray cluster: {ray.cluster_resources()}")

    def _setup_tracking(self):
        """Setup tracking with MLflow and Aim."""
        # MLflow setup
        mlflow.set_experiment(self.experiment_name)

        # Aim setup (if available)
        try:
            self.aim_run = aim.Run(
                repo="aim://aim-server.aim-tracking.svc.cluster.local:53800",
                experiment=self.experiment_name,
            )
            logger.info("✅ Aim tracking initialized")
        except Exception as e:
            logger.warning(f"⚠️ Aim tracking failed: {e}")
            self.aim_run = None

        # Enhanced MLflow logger
        self.mlflow_logger = MlflowEnhancedLogger(
            experiment_name=self.experiment_name,
            artifact_location="s3://mnemosyne-data/mlflow-artifacts/",
            s3_config=self.s3_config,
        )

    def train(
        self,
        max_steps: int = 50000,
        eval_steps: int = 1000,
        save_steps: int = 5000,
        gradient_accumulation_steps: int = 4,
        resume_from_checkpoint: Optional[str] = None,
    ):
        """Run production training."""

        with mlflow.start_run():
            # Log hyperparameters
            mlflow.log_params(
                {
                    "config_name": self.config_name,
                    "max_steps": max_steps,
                    "eval_steps": eval_steps,
                    "save_steps": save_steps,
                    "num_workers": self.num_workers,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                }
            )

            # Log model configuration
            self.mlflow_logger.log_config(self.config)

            if self.aim_run:
                self.aim_run["hparams"] = {
                    "config_name": self.config_name,
                    "max_steps": max_steps,
                    "eval_steps": eval_steps,
                    "save_steps": save_steps,
                }

            # Initialize model
            model = MnemosyneWithDiffusion(self.config)
            logger.info(
                f"📦 Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M"
            )

            # Setup distributed trainer
            trainer = RayDistributedTrainer(
                model=model,
                config=self.config,
                data_module=self.data_module,
                num_workers=self.num_workers,
                s3_config=self.s3_config,
            )

            # Load checkpoint if resuming
            start_step = 0
            if resume_from_checkpoint:
                start_step = trainer.load_checkpoint(resume_from_checkpoint)
                logger.info(f"🔄 Resumed from step {start_step}")

            # Training loop
            logger.info("🏁 Starting production training...")
            start_time = time.time()

            for step in range(start_step, max_steps):
                try:
                    # Training step
                    metrics = trainer.train_step()

                    # Log metrics
                    if step % 10 == 0:  # Log every 10 steps
                        self._log_metrics(metrics, step)

                    # Evaluation
                    if step % eval_steps == 0 and step > 0:
                        eval_metrics = trainer.evaluate()
                        self._log_metrics(eval_metrics, step, prefix="eval_")
                        logger.info(
                            f"📊 Step {step}: Loss={metrics.get('loss', 0):.4f}, "
                            f"Eval Loss={eval_metrics.get('loss', 0):.4f}"
                        )

                    # Save checkpoint
                    if step % save_steps == 0 and step > 0:
                        checkpoint_path = (
                            f"s3://mnemosyne-data/checkpoints/mnemosyne_step_{step}.pt"
                        )
                        trainer.save_checkpoint(checkpoint_path, step)
                        logger.info(f"💾 Checkpoint saved: {checkpoint_path}")

                    # Progress update
                    if step % 100 == 0:
                        elapsed = time.time() - start_time
                        steps_per_sec = step / elapsed if elapsed > 0 else 0
                        eta_seconds = (max_steps - step) / steps_per_sec if steps_per_sec > 0 else 0
                        eta_hours = eta_seconds / 3600

                        logger.info(
                            f"⏱️ Step {step}/{max_steps} ({step/max_steps*100:.1f}%) - "
                            f"{steps_per_sec:.2f} steps/sec - ETA: {eta_hours:.1f}h"
                        )

                except Exception as e:
                    logger.error(f"❌ Training error at step {step}: {e}")
                    # Save emergency checkpoint
                    emergency_path = f"s3://mnemosyne-data/checkpoints/emergency_step_{step}.pt"
                    trainer.save_checkpoint(emergency_path, step)
                    raise

            # Final checkpoint
            final_path = f"s3://mnemosyne-data/checkpoints/mnemosyne_final_{max_steps}.pt"
            trainer.save_checkpoint(final_path, max_steps)

            # Final evaluation
            final_metrics = trainer.evaluate()
            self._log_metrics(final_metrics, max_steps, prefix="final_")

            total_time = time.time() - start_time
            logger.info(f"✅ Training completed! Total time: {total_time/3600:.1f}h")

            # Log final results
            mlflow.log_metrics(
                {
                    "total_training_time_hours": total_time / 3600,
                    "final_step": max_steps,
                    "steps_per_hour": max_steps / (total_time / 3600),
                }
            )

            if self.aim_run:
                self.aim_run["final_metrics"] = final_metrics
                self.aim_run.close()

            return final_path

    def _log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ""):
        """Log metrics to all trackers."""
        # MLflow
        mlflow_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
        mlflow.log_metrics(mlflow_metrics, step=step)

        # Aim
        if self.aim_run:
            for key, value in metrics.items():
                self.aim_run.track(value, name=f"{prefix}{key}", step=step)

    def evaluate_model(self, checkpoint_path: str) -> Dict[str, float]:
        """Evaluate a trained model."""
        logger.info(f"🔍 Evaluating model: {checkpoint_path}")

        # Load model
        model = MnemosyneWithDiffusion(self.config)
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        # Setup trainer for evaluation
        trainer = RayDistributedTrainer(
            model=model,
            config=self.config,
            data_module=self.data_module,
            num_workers=self.num_workers,
            s3_config=self.s3_config,
        )

        # Run evaluation
        metrics = trainer.evaluate()

        logger.info(f"📊 Evaluation results: {metrics}")
        return metrics


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Mnemosyne Production Training")
    parser.add_argument("--config", default="full", help="Configuration name")
    parser.add_argument("--ray-address", help="Ray cluster address")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers")
    parser.add_argument("--max-steps", type=int, default=50000, help="Maximum training steps")
    parser.add_argument("--eval-steps", type=int, default=1000, help="Evaluation frequency")
    parser.add_argument("--save-steps", type=int, default=5000, help="Checkpoint frequency")
    parser.add_argument(
        "--gradient-accumulation", type=int, default=4, help="Gradient accumulation steps"
    )
    parser.add_argument("--resume", help="Resume from checkpoint")
    parser.add_argument("--experiment", default="mnemosyne_production", help="Experiment name")
    parser.add_argument("--evaluate-only", help="Only evaluate this checkpoint")

    args = parser.parse_args()

    # Initialize trainer
    trainer = ProductionTrainer(
        config_name=args.config,
        ray_address=args.ray_address,
        num_workers=args.num_workers,
        experiment_name=args.experiment,
    )

    if args.evaluate_only:
        # Evaluation only
        metrics = trainer.evaluate_model(args.evaluate_only)
        print("📊 Evaluation Results:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    else:
        # Training
        final_checkpoint = trainer.train(
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            gradient_accumulation_steps=args.gradient_accumulation,
            resume_from_checkpoint=args.resume,
        )

        print(f"✅ Training completed! Final checkpoint: {final_checkpoint}")


if __name__ == "__main__":
    main()
