#!/usr/bin/env python3
"""
Smoke test training script for Mnemosyne - 9 hour validation run.

This script can run in two modes:
1. Direct training (recommended for smoke test) - uses preset hyperparameters
2. Hyperparameter tuning + training - uses Ray Tune for optimization

For 9-hour smoke test, mode 1 is recommended to verify full pipeline.
"""

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import ray
import yaml
from ray import tune
from ray.air import RunConfig, ScalingConfig
from ray.air.integrations.mlflow import MLflowLoggerCallback
from ray.train.torch import TorchTrainer


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(__name__)


class SmokeTestTrainer:
    """Trainer for smoke test with optional hyperparameter tuning."""

    def __init__(self, config_path: str, mode: str = "direct"):
        self.config = load_config(config_path)
        self.mode = mode  # "direct" or "tune"
        self.logger = setup_logging()

        # Initialize Ray if not already done
        if not ray.is_initialized():
            cluster_address = self.config.get("ray_config", {}).get("cluster_address")
            if cluster_address:
                try:
                    ray.init(address=cluster_address)
                    self.logger.info(f"✅ Connected to Ray cluster: {cluster_address}")
                except Exception as e:
                    self.logger.warning(f"⚠️ Failed to connect to Ray cluster: {e}")
                    self.logger.info("🔄 Falling back to local Ray instance...")
                    ray.init()
            else:
                ray.init()

        self.logger.info(f"🚀 Starting smoke test in {mode} mode")
        self.logger.info(
            f"📊 Target duration: {self.config.get('hardware', {}).get('target_duration_hours', 9)} hours"
        )

    def train_function(self, hyperparams: Dict[str, Any]) -> Dict[str, float]:
        """
        Main training function that can be used for both direct training and tuning.
        """
        import torch
        import torch.nn as nn
        from ray.train import report
        from torch.utils.data import DataLoader

        # Mock training loop for smoke test
        # In real implementation, this would load our Mnemosyne model
        # Simulate training epochs
        num_epochs = hyperparams.get("num_epochs", 10)
        batch_size = hyperparams.get("batch_size", 8)
        learning_rate = hyperparams.get("learning_rate", 3e-4)

        self.logger.info(
            f"🎯 Training with: epochs={num_epochs}, batch_size={batch_size}, lr={learning_rate}"
        )

        # Simulate loss progression
        for epoch in range(num_epochs):
            # Simulate training step
            train_loss = 4.0 - (epoch * 0.3) + (torch.rand(1).item() * 0.1)
            val_loss = train_loss + 0.1 + (torch.rand(1).item() * 0.05)

            # Calculate metrics
            perplexity = torch.exp(torch.tensor(val_loss)).item()

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "perplexity": perplexity,
                "learning_rate": learning_rate,
                "memory_usage": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
            }

            # Report metrics (for Ray Tune or logging)
            report(metrics)

            # Simulate time per epoch (for 9-hour target)
            time.sleep(1)  # 1 second per epoch for demo

            self.logger.info(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Return final metrics
        return {
            "final_train_loss": train_loss,
            "final_val_loss": val_loss,
            "final_perplexity": perplexity,
        }

    def run_direct_training(self) -> Dict[str, float]:
        """Run direct training with preset hyperparameters."""
        self.logger.info("🎯 Running direct training (no hyperparameter tuning)")

        # Use hyperparameters from config
        training_config = self.config["training_config"]
        hyperparams = {
            "num_epochs": training_config.get("max_steps", 5000) // 100,  # Convert steps to epochs
            "batch_size": training_config.get("batch_size", 8),
            "learning_rate": training_config.get("learning_rate", 3e-4),
            "gradient_accumulation_steps": training_config.get("gradient_accumulation_steps", 4),
            "weight_decay": training_config.get("weight_decay", 0.01),
        }

        # Setup TorchTrainer for distributed training
        trainer = TorchTrainer(
            train_loop_per_worker=lambda config: self.train_function(config),
            train_loop_config=hyperparams,
            scaling_config=ScalingConfig(
                num_workers=self.config["ray_config"].get("num_workers", 1),
                use_gpu=True,
                resources_per_worker={"CPU": 2, "GPU": 1},
            ),
            run_config=RunConfig(
                name=self.config["experiment_config"]["name"],
                callbacks=[
                    MLflowLoggerCallback(
                        tracking_uri="http://<gpu-host>:30500",
                        experiment_name=self.config["experiment_config"]["name"],
                    )
                ],
            ),
        )

        # Run training
        result = trainer.fit()
        self.logger.info(f"✅ Training completed: {result.metrics}")

        return result.metrics

    def run_hyperparameter_tuning(self) -> Dict[str, float]:
        """Run hyperparameter tuning followed by best training."""
        self.logger.info("🔍 Running hyperparameter tuning + training")

        # Define search space
        search_space = {
            "learning_rate": tune.loguniform(1e-5, 1e-3),
            "batch_size": tune.choice([4, 8, 16]),
            "num_epochs": tune.choice([5, 10, 15]),
            "weight_decay": tune.loguniform(1e-5, 1e-1),
            "gradient_accumulation_steps": tune.choice([2, 4, 8]),
        }

        # Configure tuning
        tuner = tune.Tuner(
            tune.with_resources(
                self.train_function,
                resources={"CPU": 2, "GPU": 0.5},  # Share GPU for parallel trials
            ),
            tune_config=tune.TuneConfig(
                metric="final_val_loss",
                mode="min",
                num_samples=8,  # Limited for 9-hour window
                max_concurrent_trials=2,
            ),
            param_space=search_space,
            run_config=RunConfig(
                name=f"{self.config['experiment_config']['name']}_tune",
                callbacks=[
                    MLflowLoggerCallback(
                        tracking_uri="http://<gpu-host>:30500",
                        experiment_name=f"{self.config['experiment_config']['name']}_hyperopt",
                    )
                ],
            ),
        )

        # Run tuning
        results = tuner.fit()
        best_result = results.get_best_result()

        self.logger.info(f"🏆 Best hyperparameters: {best_result.config}")
        self.logger.info(f"🎯 Best validation loss: {best_result.metrics['final_val_loss']:.4f}")

        # Now run full training with best hyperparameters
        self.logger.info("🚀 Running full training with best hyperparameters...")

        # Scale up for final training
        best_hyperparams = best_result.config.copy()
        best_hyperparams["num_epochs"] = 50  # Longer final training

        final_trainer = TorchTrainer(
            train_loop_per_worker=lambda config: self.train_function(config),
            train_loop_config=best_hyperparams,
            scaling_config=ScalingConfig(
                num_workers=self.config["ray_config"].get("num_workers", 1),
                use_gpu=True,
                resources_per_worker={"CPU": 2, "GPU": 1},
            ),
            run_config=RunConfig(
                name=f"{self.config['experiment_config']['name']}_final",
                callbacks=[
                    MLflowLoggerCallback(
                        tracking_uri="http://<gpu-host>:30500",
                        experiment_name=self.config["experiment_config"]["name"],
                    )
                ],
            ),
        )

        final_result = trainer.fit()
        self.logger.info(f"✅ Final training completed: {final_result.metrics}")

        return final_result.metrics

    def run(self) -> Dict[str, float]:
        """Run smoke test in the specified mode."""
        start_time = time.time()

        try:
            if self.mode == "direct":
                result = self.run_direct_training()
            elif self.mode == "tune":
                result = self.run_hyperparameter_tuning()
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            duration_hours = (time.time() - start_time) / 3600
            self.logger.info(f"🏁 Smoke test completed in {duration_hours:.2f} hours")

            # Add duration to results
            result["training_duration_hours"] = duration_hours

            return result

        except Exception as e:
            self.logger.error(f"❌ Smoke test failed: {e}")
            raise
        finally:
            # Cleanup
            if ray.is_initialized():
                ray.shutdown()


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description="Mnemosyne Smoke Test Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/smoke_test_config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["direct", "tune"],
        default="direct",
        help="Training mode: 'direct' for preset hyperparams, 'tune' for hyperparameter optimization",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        help="Only validate configuration without running training",
    )

    args = parser.parse_args()

    # Validate config exists
    if not Path(args.config).exists():
        print(f"❌ Configuration file not found: {args.config}")
        exit(1)

    print("🧪 Mnemosyne Smoke Test Training")
    print("=" * 50)
    print(f"📋 Config: {args.config}")
    print(f"🎯 Mode: {args.mode}")

    if args.mode == "direct":
        print("⚡ Direct training - using preset hyperparameters for fast validation")
        print("   Recommended for: Pipeline validation, smoke testing, debugging")
    else:
        print("🔍 Hyperparameter tuning - optimizing then training with best params")
        print("   Recommended for: Performance optimization, research experiments")

    print()

    if args.validate_config:
        try:
            config = load_config(args.config)
            print("✅ Configuration is valid")
            print(
                f"🎯 Target duration: {config.get('hardware', {}).get('target_duration_hours', 'unknown')} hours"
            )
            print(
                f"📊 Model size: {config.get('model_config', {}).get('d_model', 'unknown')} dimensions"
            )
            return
        except Exception as e:
            print(f"❌ Configuration error: {e}")
            exit(1)

    # Run smoke test
    trainer = SmokeTestTrainer(args.config, args.mode)
    result = trainer.run()

    print("\n" + "=" * 50)
    print("🎉 SMOKE TEST RESULTS")
    print("=" * 50)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
