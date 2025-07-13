#!/usr/bin/env python3
"""
Simple training script for SEDD model - works with existing codebase.
Uses Ray for distributed training across your 2 GPUs.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import boto3
import ray
import torch
from dotenv import load_dotenv
from ray import train
from ray.train import RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def train_func(config):
    """Training function that runs on each Ray worker."""
    # Import here to avoid serialization issues
    import wandb
    from torch.utils.data import DataLoader

    from src.data.text_dataset import TextDataset
    from src.model.discrete_diffusion import DiscreteDiffusionModel
    from src.training.trainer import DiscreteDiffusionTrainer

    # Initialize wandb if API key is provided
    if config.get("wandb_api_key"):
        wandb.init(
            project=config.get("wandb_project", "sedd-training"),
            name=config.get("experiment_name"),
            config=config,
        )

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Create model
    model_config = {
        "vocab_size": 50257,
        "hidden_dim": config.get("hidden_dim", 768),
        "num_layers": config.get("num_layers", 12),
        "num_heads": config.get("num_heads", 12),
        "max_seq_length": config.get("max_seq_length", 1024),
        "dropout": config.get("dropout", 0.1),
        "num_timesteps": config.get("num_timesteps", 1000),
    }

    model = DiscreteDiffusionModel(**model_config).to(device)

    # Create dataset
    dataset = TextDataset(
        data_path=config["data_path"],
        max_length=config.get("max_seq_length", 1024),
        tokenizer_name="gpt2",
    )

    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # Create trainer
    trainer = DiscreteDiffusionTrainer(
        model=model,
        device=device,
        learning_rate=config.get("learning_rate", 1e-4),
        warmup_steps=config.get("warmup_steps", 1000),
        use_ema=config.get("use_ema", True),
        ema_decay=config.get("ema_decay", 0.999),
    )

    # Training loop
    global_step = 0
    for epoch in range(config["num_epochs"]):
        epoch_loss = 0
        num_batches = 0

        for batch in dataloader:
            loss = trainer.train_step(batch)
            epoch_loss += loss
            num_batches += 1
            global_step += 1

            # Report metrics
            if global_step % 100 == 0:
                avg_loss = epoch_loss / num_batches
                metrics = {
                    "loss": loss,
                    "avg_loss": avg_loss,
                    "epoch": epoch,
                    "global_step": global_step,
                    "learning_rate": trainer.get_learning_rate(),
                }

                # Report to Ray
                train.report(metrics)

                # Log to wandb if available
                if wandb.run:
                    wandb.log(metrics)

                logger.info(f"Step {global_step}: loss={loss:.4f}, avg_loss={avg_loss:.4f}")

            # Checkpoint
            if global_step % config.get("checkpoint_freq", 5000) == 0:
                checkpoint_path = Path(config["checkpoint_dir"]) / f"checkpoint_{global_step}.pt"
                trainer.save_checkpoint(checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")

    # Final save
    final_path = Path(config["checkpoint_dir"]) / "final_model.pt"
    trainer.save_checkpoint(final_path)
    logger.info(f"Training complete! Final model saved to {final_path}")


def main():
    parser = argparse.ArgumentParser(description="Train SEDD Model")

    # Basic arguments
    parser.add_argument("--data-path", type=str, required=True, help="Path to training data")
    parser.add_argument(
        "--checkpoint-dir", type=str, default="./checkpoints", help="Directory to save checkpoints"
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="Experiment name")

    # Model arguments
    parser.add_argument("--hidden-dim", type=int, default=768, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--num-heads", type=int, default=12, help="Number of attention heads")
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument(
        "--num-timesteps", type=int, default=1000, help="Number of diffusion timesteps"
    )

    # Training arguments
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per GPU")
    parser.add_argument("--num-epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--warmup-steps", type=int, default=1000, help="Warmup steps")
    parser.add_argument("--checkpoint-freq", type=int, default=5000, help="Checkpoint frequency")

    # Distributed training
    parser.add_argument("--num-gpus", type=int, default=2, help="Number of GPUs to use")
    parser.add_argument(
        "--ray-address", type=str, default="<gpu-host>:10001", help="Ray cluster address"
    )

    # Monitoring
    parser.add_argument("--use-wandb", action="store_true", help="Use Weights & Biases for logging")
    parser.add_argument(
        "--wandb-project", type=str, default="sedd-training", help="W&B project name"
    )

    args = parser.parse_args()

    # Connect to Ray
    logger.info(f"Connecting to Ray at {args.ray_address}")
    ray.init(address=args.ray_address)

    # Check resources
    resources = ray.available_resources()
    logger.info(f"Available resources: {resources}")

    # Create experiment name
    if args.experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"sedd_{timestamp}"

    # Create checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir) / args.experiment_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Prepare config
    train_config = {
        "data_path": args.data_path,
        "checkpoint_dir": str(checkpoint_dir),
        "experiment_name": args.experiment_name,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "max_seq_length": args.max_seq_length,
        "num_timesteps": args.num_timesteps,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "checkpoint_freq": args.checkpoint_freq,
        "wandb_api_key": os.getenv("WANDB_API_KEY") if args.use_wandb else None,
        "wandb_project": args.wandb_project,
    }

    # Create trainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_func,
        train_loop_config=train_config,
        scaling_config=ScalingConfig(
            num_workers=args.num_gpus, use_gpu=True, resources_per_worker={"GPU": 1, "CPU": 4}
        ),
        run_config=RunConfig(
            name=args.experiment_name,
            storage_path=str(checkpoint_dir),
        ),
    )

    # Start training
    logger.info(f"Starting training with {args.num_gpus} GPUs")
    logger.info(f"Experiment: {args.experiment_name}")
    logger.info(f"Checkpoints: {checkpoint_dir}")

    result = trainer.fit()

    logger.info("Training complete!")
    logger.info(f"Final metrics: {result.metrics}")

    ray.shutdown()


if __name__ == "__main__":
    main()
