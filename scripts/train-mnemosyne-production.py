#!/usr/bin/env python3
"""
Production training script for Mnemosyne with fault tolerance and checkpointing.
Supports resuming from checkpoints and handles failures gracefully.
"""

import argparse
import json
import logging
import os
import signal
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pyarrow.fs as pa_fs
import ray
import ray.data
import torch
from ray import train
from ray.train import CheckpointConfig, FailureConfig, RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer
from ray.tune.schedulers import AsyncHyperBandScheduler

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables
from dotenv import load_dotenv
from transformers import AutoTokenizer

from src.config.hyperparameters import (
    get_efficiency_hyperparams,
    get_full_hyperparams,
    get_neurosymbolic_hyperparams,
)
from src.data.dataset import create_dataloaders
from src.models.mnemosyne_model import MnemosyneWithDiffusion
from src.tracking.mlflow_enhanced import MnemosyneMLflowTracker

load_dotenv(".env.cluster")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ProductionTrainer:
    """Production-ready trainer with checkpointing and fault tolerance."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.start_epoch = 0
        self.start_step = 0
        self.best_perplexity = float("inf")

    def load_checkpoint(self, checkpoint_path: Optional[str] = None) -> Optional[Dict]:
        """Load checkpoint from path or Ray Train checkpoint."""
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            return checkpoint

        # Try to get Ray Train checkpoint
        checkpoint = train.get_checkpoint()
        if checkpoint:
            with checkpoint.as_directory() as checkpoint_dir:
                checkpoint_path = Path(checkpoint_dir) / "checkpoint.pt"
                if checkpoint_path.exists():
                    logger.info(f"Loading Ray checkpoint from {checkpoint_path}")
                    return torch.load(checkpoint_path, map_location="cpu")

        return None

    def save_checkpoint(
        self,
        model,
        optimizer,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ):
        """Save checkpoint with all necessary information."""
        checkpoint = {
            "epoch": epoch,
            "step": step,
            "model_state_dict": model.module.state_dict()
            if hasattr(model, "module")
            else model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
            "best_perplexity": self.best_perplexity,
        }

        # Save to temporary directory
        temp_checkpoint_dir = Path("/tmp/mnemosyne_checkpoint")
        temp_checkpoint_dir.mkdir(exist_ok=True)
        checkpoint_path = temp_checkpoint_dir / "checkpoint.pt"

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint at epoch {epoch}, step {step}")

        # Report checkpoint to Ray Train
        train.report(metrics, checkpoint=train.Checkpoint.from_directory(str(temp_checkpoint_dir)))

        # Also save best model separately
        if is_best:
            best_path = temp_checkpoint_dir / "best_model.pt"
            torch.save(
                {
                    "model_state_dict": checkpoint["model_state_dict"],
                    "config": self.config,
                    "metrics": metrics,
                },
                best_path,
            )
            logger.info(f"Saved best model with perplexity: {metrics['perplexity']:.4f}")


def train_loop_per_worker(config: Dict[str, Any]):
    """Production training loop with checkpointing and error handling."""

    trainer = ProductionTrainer(config)

    # Setup graceful shutdown
    def signal_handler(signum, frame):
        logger.info("Received termination signal, saving checkpoint...")
        # Will trigger checkpoint save at current state
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    try:
        # Get hyperparameters
        config_name = config["config_name"]
        if config_name == "full":
            hyperparams = get_full_hyperparams()
        elif config_name == "efficiency":
            hyperparams = get_efficiency_hyperparams()
        elif config_name == "neurosymbolic":
            hyperparams = get_neurosymbolic_hyperparams()
        else:
            raise ValueError(f"Unknown config: {config_name}")

        # Update hyperparameters from config
        hyperparams.training.batch_size = config["batch_size"]
        hyperparams.training.learning_rate = config.get(
            "learning_rate", hyperparams.training.learning_rate
        )
        hyperparams.training.gradient_accumulation_steps = config.get(
            "gradient_accumulation_steps", 1
        )

        # Create model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MnemosyneWithDiffusion(hyperparams).to(device)

        # Create optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=hyperparams.training.learning_rate,
            weight_decay=hyperparams.training.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=config.get("warmup_steps", 1000), T_mult=2, eta_min=1e-7
        )

        # Load checkpoint if exists
        checkpoint = trainer.load_checkpoint(config.get("resume_from"))
        if checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            trainer.start_epoch = checkpoint["epoch"]
            trainer.start_step = checkpoint["step"]
            trainer.best_perplexity = checkpoint.get("best_perplexity", float("inf"))
            logger.info(f"Resumed from epoch {trainer.start_epoch}, step {trainer.start_step}")

        # Use DDP if multiple GPUs
        model = train.torch.prepare_model(model)

        # Setup tracking (only on rank 0)
        tracker = None
        if train.get_context().get_world_rank() == 0:
            tracker = MnemosyneMLflowTracker(
                experiment_name=config["experiment_name"], run_name=config["run_name"]
            )
            tracker.start_run(hyperparams, model)

        # Get dataset shard
        train_dataset_shard = train.get_dataset_shard("train")
        val_dataset_shard = train.get_dataset_shard("val") if "val" in config else None

        # Training state
        global_step = trainer.start_step
        accumulation_counter = 0

        # Training loop
        for epoch in range(trainer.start_epoch, config["num_epochs"]):
            epoch_loss = 0
            epoch_steps = 0

            # Training
            model.train()
            for batch_idx, batch in enumerate(
                train_dataset_shard.iter_torch_batches(
                    batch_size=config["batch_size"],
                    local_shuffle_buffer_size=config.get("shuffle_buffer_size", 1000),
                )
            ):
                # Skip batches if resuming
                if global_step < trainer.start_step:
                    global_step += 1
                    continue

                # Move batch to device
                batch = {k: v.to(device) for k, v in batch.items()}

                # Add timesteps for diffusion
                batch_size = batch["input_ids"].shape[0]
                batch["timesteps"] = torch.randint(
                    0, hyperparams.diffusion.num_timesteps, (batch_size,), device=device
                )

                # Forward pass
                outputs = model(**batch)

                # Calculate total loss
                loss = outputs["loss"]
                if "moe_load_balancing_loss" in outputs:
                    loss = (
                        loss
                        + config.get("moe_loss_weight", 0.01) * outputs["moe_load_balancing_loss"]
                    )

                # Gradient accumulation
                loss = loss / hyperparams.training.gradient_accumulation_steps
                loss.backward()

                accumulation_counter += 1

                # Optimizer step
                if accumulation_counter >= hyperparams.training.gradient_accumulation_steps:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), hyperparams.training.max_grad_norm
                    )

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    accumulation_counter = 0

                    # Metrics
                    epoch_loss += loss.item() * hyperparams.training.gradient_accumulation_steps
                    epoch_steps += 1
                    global_step += 1

                    # Log metrics
                    if global_step % config.get("log_interval", 10) == 0:
                        metrics = {
                            "loss": loss.item() * hyperparams.training.gradient_accumulation_steps,
                            "perplexity": torch.exp(outputs["loss"]).item(),
                            "learning_rate": scheduler.get_last_lr()[0],
                            "epoch": epoch,
                            "step": global_step,
                        }

                        # Add auxiliary metrics
                        for key in [
                            "moe_load_balancing_loss",
                            "memory_utilization",
                            "reasoning_steps",
                        ]:
                            if key in outputs:
                                metrics[key] = (
                                    outputs[key].item()
                                    if torch.is_tensor(outputs[key])
                                    else outputs[key]
                                )

                        # Log to tracker
                        if tracker:
                            tracker.log_training_metrics(metrics, global_step)

                        # Log to console
                        if global_step % config.get("print_interval", 100) == 0:
                            logger.info(
                                f"Epoch {epoch} Step {global_step} | "
                                f"Loss: {metrics['loss']:.4f} | "
                                f"Perplexity: {metrics['perplexity']:.2f} | "
                                f"LR: {metrics['learning_rate']:.2e}"
                            )

                    # Checkpoint
                    if global_step % config.get("checkpoint_interval", 1000) == 0:
                        avg_loss = epoch_loss / max(epoch_steps, 1)
                        checkpoint_metrics = {
                            "loss": avg_loss,
                            "perplexity": torch.exp(torch.tensor(avg_loss)).item(),
                            "epoch": epoch,
                            "step": global_step,
                        }

                        is_best = checkpoint_metrics["perplexity"] < trainer.best_perplexity
                        if is_best:
                            trainer.best_perplexity = checkpoint_metrics["perplexity"]

                        trainer.save_checkpoint(
                            model, optimizer, epoch, global_step, checkpoint_metrics, is_best
                        )

                    # Early stopping check
                    if global_step >= config.get("max_steps", float("inf")):
                        logger.info(f"Reached max steps ({config['max_steps']}), stopping training")
                        return

            # Validation
            if val_dataset_shard and epoch % config.get("eval_interval", 1) == 0:
                model.eval()
                val_loss = 0
                val_steps = 0

                with torch.no_grad():
                    for batch in val_dataset_shard.iter_torch_batches(
                        batch_size=config["batch_size"]
                    ):
                        batch = {k: v.to(device) for k, v in batch.items()}
                        batch["timesteps"] = torch.randint(
                            0,
                            hyperparams.diffusion.num_timesteps,
                            (batch["input_ids"].shape[0],),
                            device=device,
                        )

                        outputs = model(**batch)
                        val_loss += outputs["loss"].item()
                        val_steps += 1

                        if val_steps >= config.get("max_eval_steps", 100):
                            break

                avg_val_loss = val_loss / max(val_steps, 1)
                val_perplexity = torch.exp(torch.tensor(avg_val_loss)).item()

                logger.info(
                    f"Epoch {epoch} Validation | "
                    f"Loss: {avg_val_loss:.4f} | "
                    f"Perplexity: {val_perplexity:.2f}"
                )

                if tracker:
                    tracker.log_validation_metrics(
                        {"val_loss": avg_val_loss, "val_perplexity": val_perplexity}, global_step
                    )

                # Save if best validation
                is_best = val_perplexity < trainer.best_perplexity
                if is_best:
                    trainer.best_perplexity = val_perplexity
                    trainer.save_checkpoint(
                        model,
                        optimizer,
                        epoch,
                        global_step,
                        {"val_perplexity": val_perplexity},
                        is_best=True,
                    )

    except KeyboardInterrupt:
        logger.info("Training interrupted, saving checkpoint...")
        trainer.save_checkpoint(
            model, optimizer, epoch, global_step, {"interrupted": True, "step": global_step}
        )
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


def load_datasets_from_s3(
    s3_endpoint: str,
    bucket: str = "mnemosyne-data",
    datasets: Optional[list] = None,
    tokenizer_name: str = "gpt2",
    max_length: int = 512,
    val_split: float = 0.1,
) -> tuple[ray.data.Dataset, ray.data.Dataset]:
    """Load and preprocess datasets from S3."""

    from scripts.train_mnemosyne_ray_data import DataPreprocessor
    from scripts.train_mnemosyne_ray_data import load_datasets_from_s3 as load_raw

    # Load raw datasets
    combined_dataset = load_raw(s3_endpoint, bucket, datasets)

    # Preprocess
    preprocessor = DataPreprocessor(tokenizer_name, max_length)
    dataset = combined_dataset.map_batches(preprocessor, batch_format="numpy", num_cpus=0.5)

    # Split into train/val
    train_dataset, val_dataset = dataset.train_test_split(test_size=val_split)

    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(description="Mnemosyne Production Training")

    # Model configuration
    parser.add_argument(
        "--config",
        default="full",
        choices=["full", "efficiency", "neurosymbolic"],
        help="Model configuration",
    )

    # Training configuration
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per worker")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of distributed workers")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU for training")
    parser.add_argument("--num-epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--max-steps", type=int, default=100000, help="Maximum training steps")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps"
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint-interval", type=int, default=1000, help="Checkpoint save interval (steps)"
    )
    parser.add_argument("--resume-from", type=str, help="Resume from checkpoint path")
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="mnemosyne_production",
        help="Experiment name for tracking",
    )

    # Data configuration
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fineweb-edu", "the-stack-v2-python", "wikipedia"],
        help="Datasets to use",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument(
        "--shuffle-buffer-size", type=int, default=10000, help="Shuffle buffer size"
    )

    # Infrastructure
    parser.add_argument(
        "--ray-address",
        type=str,
        default=os.getenv("RAY_ADDRESS", "auto"),
        help="Ray cluster address",
    )
    parser.add_argument(
        "--s3-endpoint",
        type=str,
        default=os.getenv(
            "S3_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        ),
        help="S3 endpoint for data",
    )

    # Monitoring
    parser.add_argument("--log-interval", type=int, default=10, help="Logging interval (steps)")
    parser.add_argument("--eval-interval", type=int, default=1, help="Evaluation interval (epochs)")
    parser.add_argument("--max-eval-steps", type=int, default=100, help="Maximum evaluation steps")

    args = parser.parse_args()

    print("🚀 Mnemosyne Production Training")
    print("=" * 50)
    print(f"Configuration: {args.config}")
    print(f"Batch size: {args.batch_size} (×{args.gradient_accumulation_steps} accumulation)")
    print(f"Workers: {args.num_workers}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Max steps: {args.max_steps}")
    print(f"Checkpoint interval: {args.checkpoint_interval} steps")
    if args.resume_from:
        print(f"Resuming from: {args.resume_from}")
    print()

    # Initialize Ray
    if args.ray_address != "auto":
        ray.init(address=args.ray_address)
    else:
        ray.init()

    print(f"✅ Connected to Ray cluster")
    print(f"📊 Resources: {ray.available_resources()}")
    print()

    # Load datasets
    print("📥 Loading datasets from S3...")
    train_dataset, val_dataset = load_datasets_from_s3(
        s3_endpoint=args.s3_endpoint,
        datasets=args.datasets,
        tokenizer_name="gpt2",
        max_length=args.max_length,
    )

    print(f"📊 Train samples: {train_dataset.count()}, Val samples: {val_dataset.count()}")

    # Training configuration
    train_config = {
        "config_name": args.config,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "checkpoint_interval": args.checkpoint_interval,
        "resume_from": args.resume_from,
        "experiment_name": args.experiment_name,
        "run_name": f"prod_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "log_interval": args.log_interval,
        "eval_interval": args.eval_interval,
        "max_eval_steps": args.max_eval_steps,
        "shuffle_buffer_size": args.shuffle_buffer_size,
    }

    # Ray Train configuration
    scaling_config = ScalingConfig(
        num_workers=args.num_workers,
        use_gpu=args.use_gpu,
        resources_per_worker={"CPU": 4, "GPU": 1 if args.use_gpu else 0},
    )

    # Checkpointing configuration
    checkpoint_config = CheckpointConfig(
        num_to_keep=3, checkpoint_score_attribute="perplexity", checkpoint_score_order="min"
    )

    # Run configuration with fault tolerance
    run_config = RunConfig(
        name=f"mnemosyne_{args.config}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        storage_path="/tmp/ray_results",
        checkpoint_config=checkpoint_config,
        failure_config=FailureConfig(max_failures=3),
        verbose=2,
    )

    # Create trainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=train_config,
        scaling_config=scaling_config,
        run_config=run_config,
        datasets={"train": train_dataset, "val": val_dataset},
    )

    # Start training
    print("\n🏋️ Starting production training...")
    print("📌 Features:")
    print("  - Automatic checkpointing every", args.checkpoint_interval, "steps")
    print("  - Fault tolerance with up to 3 retries")
    print("  - Gradient accumulation for larger effective batch size")
    print("  - Best model tracking based on validation perplexity")
    print("  - Graceful shutdown on SIGTERM/SIGINT")
    print()

    result = trainer.fit()

    # Print results
    print("\n📊 Training Results:")
    print(f"Best perplexity: {result.metrics.get('perplexity', 'N/A'):.2f}")
    print(f"Final loss: {result.metrics.get('loss', 'N/A'):.4f}")
    print(f"Total steps: {result.metrics.get('step', 'N/A')}")

    # Save final checkpoint location
    if result.checkpoint:
        with result.checkpoint.as_directory() as checkpoint_dir:
            print(f"\n📦 Final checkpoint: {checkpoint_dir}")

            # Copy best model to persistent storage
            best_model_path = Path(checkpoint_dir) / "best_model.pt"
            if best_model_path.exists():
                output_path = Path(f"models/mnemosyne_{args.config}_best.pt")
                output_path.parent.mkdir(exist_ok=True)
                import shutil

                shutil.copy(best_model_path, output_path)
                print(f"📁 Best model saved to: {output_path}")

    print(f"\n✅ Training completed!")
    print(f"📈 View detailed results in MLflow: http://<gpu-host>:30500")
    print(f"📊 View metrics in Grafana: http://<gpu-host>:30301")

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
