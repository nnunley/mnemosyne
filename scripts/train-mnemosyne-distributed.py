#!/usr/bin/env python3
"""
Distributed training script for Mnemosyne on Ray cluster.
Demonstrates how to use the complete model with all features.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import ray
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables
from dotenv import load_dotenv

from src.config.hyperparameters import (
    get_efficiency_hyperparams,
    get_full_hyperparams,
    get_neurosymbolic_hyperparams,
)
from src.models.mnemosyne_model import MnemosyneWithDiffusion
from src.tracking.mlflow_enhanced import MnemosyneMLflowTracker

load_dotenv(".env.cluster")


def create_dummy_data(batch_size: int, seq_len: int, vocab_size: int, device: torch.device):
    """Create dummy data for testing."""
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    attention_mask = torch.ones_like(input_ids)
    timesteps = torch.randint(0, 1000, (batch_size,), device=device)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "timesteps": timesteps,
        "labels": input_ids,  # For training
    }


@ray.remote
class MnemosyneTrainer:
    """Ray actor for distributed Mnemosyne training."""

    def __init__(self, config_name: str = "full"):
        # Get hyperparameters
        if config_name == "full":
            self.hyperparams = get_full_hyperparams()
        elif config_name == "efficiency":
            self.hyperparams = get_efficiency_hyperparams()
        elif config_name == "neurosymbolic":
            self.hyperparams = get_neurosymbolic_hyperparams()
        else:
            raise ValueError(f"Unknown config: {config_name}")

        # Create model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MnemosyneWithDiffusion(self.hyperparams).to(self.device)

        # Create optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.hyperparams.training.learning_rate,
            weight_decay=self.hyperparams.training.weight_decay,
        )

        # Setup tracking
        self.tracker = MnemosyneMLflowTracker(
            experiment_name=f"mnemosyne_distributed_{config_name}",
            run_name=f"ray_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        self.tracker.start_run(self.hyperparams, self.model)

    def train_step(self, batch_data):
        """Single training step."""
        self.model.train()

        # Move data to device
        for key in batch_data:
            if isinstance(batch_data[key], torch.Tensor):
                batch_data[key] = batch_data[key].to(self.device)

        # Forward pass
        self.optimizer.zero_grad()
        outputs = self.model(**batch_data)

        # Calculate total loss
        loss = outputs["loss"]
        if "moe_load_balancing_loss" in outputs:
            loss = loss + outputs["moe_load_balancing_loss"]

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Prepare metrics
        metrics = {"loss": loss.item(), "perplexity": torch.exp(outputs["loss"]).item()}

        # Add auxiliary metrics if available
        for key in ["moe_load_balancing_loss", "memory_utilization", "reasoning_steps"]:
            if key in outputs:
                metrics[key] = (
                    outputs[key].item() if torch.is_tensor(outputs[key]) else outputs[key]
                )

        return metrics

    def evaluate(self, batch_data):
        """Evaluation step."""
        self.model.eval()

        with torch.no_grad():
            # Move data to device
            for key in batch_data:
                if isinstance(batch_data[key], torch.Tensor):
                    batch_data[key] = batch_data[key].to(self.device)

            outputs = self.model(**batch_data)

            metrics = {
                "eval_loss": outputs["loss"].item(),
                "eval_perplexity": torch.exp(outputs["loss"]).item(),
            }

        return metrics

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "hyperparams": self.hyperparams.to_dict(),
            },
            path,
        )

    def log_metrics(self, metrics: dict, step: int):
        """Log metrics to MLflow."""
        self.tracker.log_training_metrics(metrics, step)


def main():
    parser = argparse.ArgumentParser(description="Mnemosyne Distributed Training")
    parser.add_argument(
        "--config",
        default="full",
        choices=["full", "efficiency", "neurosymbolic"],
        help="Model configuration to use",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per worker")
    parser.add_argument("--num-workers", type=int, default=2, help="Number of distributed workers")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument(
        "--ray-address",
        type=str,
        default=os.getenv("RAY_ADDRESS", "auto"),
        help="Ray cluster address",
    )

    args = parser.parse_args()

    print("🚀 Mnemosyne Distributed Training")
    print("=" * 50)
    print(f"Configuration: {args.config}")
    print(f"Batch size: {args.batch_size}")
    print(f"Workers: {args.num_workers}")
    print(f"Steps: {args.steps}")
    print(f"Ray address: {args.ray_address}")
    print()

    # Initialize Ray
    if args.ray_address != "auto":
        ray.init(address=args.ray_address)
    else:
        ray.init()

    print(f"✅ Connected to Ray cluster")
    print(f"📊 Resources: {ray.available_resources()}")
    print()

    # Create trainers
    print(f"🔧 Creating {args.num_workers} distributed trainers...")
    trainers = [MnemosyneTrainer.remote(args.config) for _ in range(args.num_workers)]

    # Training loop
    print(f"\n🏋️ Starting distributed training...")

    for step in range(args.steps):
        # Create dummy batch for each worker
        batch_data = create_dummy_data(
            batch_size=args.batch_size, seq_len=128, vocab_size=50257, device=torch.device("cpu")
        )

        # Distributed training step
        futures = [trainer.train_step.remote(batch_data) for trainer in trainers]
        metrics_list = ray.get(futures)

        # Aggregate metrics
        avg_metrics = {}
        for key in metrics_list[0].keys():
            avg_metrics[key] = sum(m[key] for m in metrics_list) / len(metrics_list)

        # Log progress
        if step % 10 == 0:
            print(
                f"Step {step:4d} | Loss: {avg_metrics['loss']:.4f} | "
                f"Perplexity: {avg_metrics['perplexity']:.2f}"
            )

        # Log to MLflow (from first worker)
        if step % 10 == 0:
            ray.get(trainers[0].log_metrics.remote(avg_metrics, step))

        # Evaluation
        if step % 50 == 0 and step > 0:
            eval_futures = [trainer.evaluate.remote(batch_data) for trainer in trainers]
            eval_metrics_list = ray.get(eval_futures)

            avg_eval_metrics = {}
            for key in eval_metrics_list[0].keys():
                avg_eval_metrics[key] = sum(m[key] for m in eval_metrics_list) / len(
                    eval_metrics_list
                )

            print(f"\n📊 Evaluation at step {step}:")
            print(f"   Eval Loss: {avg_eval_metrics['eval_loss']:.4f}")
            print(f"   Eval Perplexity: {avg_eval_metrics['eval_perplexity']:.2f}\n")

    # Save checkpoint
    print("\n💾 Saving checkpoint...")
    checkpoint_path = f"checkpoints/mnemosyne_{args.config}_distributed.pt"
    ray.get(trainers[0].save_checkpoint.remote(checkpoint_path))

    print(f"\n✅ Training completed!")
    print(f"📦 Checkpoint saved to: {checkpoint_path}")
    print(f"📈 View results in MLflow: http://<gpu-host>:30500")

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
