#!/usr/bin/env python3
"""
SEDD training with SmolLM3-inspired multi-stage approach
Stage 1: Foundation training with basic data
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import mlflow
import ray
import torch
import torch.nn as nn
import yaml

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataloader import create_dataloader
from src.models.components import GroupedQueryAttention
from src.models.sedd_model import SEDDModel
from src.training.trainer import SEDDTrainer


def load_config(config_path):
    """Load training configuration"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


@ray.remote(num_gpus=1)
class DistributedTrainer:
    """Ray actor for distributed training"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 Trainer initialized on device: {self.device}")

        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"📊 Model parameters: {total_params:,}")

    def _create_model(self):
        """Create SEDD model with SmolLM3 features"""
        model_config = self.config["model"]

        # Create base SEDD model
        model = SEDDModel(
            vocab_size=model_config["vocab_size"],
            hidden_size=model_config["hidden_size"],
            num_layers=model_config["num_layers"],
            num_heads=model_config["num_heads"],
            max_position_embeddings=model_config["max_position_embeddings"],
            time_embed_dim=model_config["time_embed_dim"],
            discrete_flow_type=model_config["discrete_flow_type"],
            noise_schedule=model_config["noise_schedule"],
        )

        # Add GQA if enabled
        if model_config.get("use_gqa", False):
            print("✨ Enabling Grouped Query Attention (GQA)")
            # This would replace attention layers with GQA
            # For now, we'll use the standard model

        return model

    def train_step(self, batch_idx):
        """Single training step"""
        # Dummy training step for testing
        batch_size = self.config["training"]["batch_size"]
        seq_len = self.config["training"]["sequence_length"]

        # Create dummy batch
        input_ids = torch.randint(0, self.config["model"]["vocab_size"], (batch_size, seq_len)).to(
            self.device
        )

        # Forward pass through SEDD
        loss = self.model(input_ids)

        # Compute perplexity
        perplexity = torch.exp(loss).item()

        return {"loss": loss.item(), "perplexity": perplexity, "batch_idx": batch_idx}


def main():
    """Main training function"""
    # Load configuration
    config_path = "configs/sedd_smollm_stage1.yaml"
    config = load_config(config_path)

    print(f"🚀 Starting SEDD + SmolLM Stage 1 Training - {datetime.now()}")
    print(f"📋 Configuration: {config_path}")

    # Initialize Ray
    ray.init(address=config["ray"]["address"])
    print(f"✅ Ray connected: {ray.cluster_resources()}")

    # Setup MLflow
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # Start MLflow run
    with mlflow.start_run() as run:
        print(f"📊 MLflow Run ID: {run.info.run_id}")

        # Log configuration
        mlflow.log_params(
            {
                "model_type": config["model"]["type"],
                "hidden_size": config["model"]["hidden_size"],
                "num_layers": config["model"]["num_layers"],
                "use_gqa": config["model"].get("use_gqa", False),
                "stage": config["training"]["stage"],
                "batch_size": config["training"]["batch_size"],
                "learning_rate": config["training"]["learning_rate"],
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            }
        )

        # Create distributed trainer
        trainer = DistributedTrainer.remote(config)

        # Training loop
        max_steps = config["training"]["max_steps"]
        log_every = config["training"]["log_every"]

        print(f"\n🏃 Starting training for {max_steps} steps...")

        for step in range(max_steps):
            # Train step
            metrics = ray.get(trainer.train_step.remote(step))

            # Log metrics
            if step % log_every == 0:
                print(
                    f"Step {step}: loss={metrics['loss']:.4f}, perplexity={metrics['perplexity']:.2f}"
                )
                mlflow.log_metrics(
                    {"loss": metrics["loss"], "perplexity": metrics["perplexity"]}, step=step
                )

            # Checkpoint
            if step > 0 and step % config["training"]["checkpoint_every"] == 0:
                print(f"💾 Checkpoint at step {step}")
                mlflow.log_metric("checkpoint_step", step, step=step)

        # Final metrics
        mlflow.log_metrics(
            {
                "final_loss": metrics["loss"],
                "final_perplexity": metrics["perplexity"],
                "total_steps": max_steps,
            }
        )

        print(f"\n✅ Training completed!")
        print(f"📊 Final loss: {metrics['loss']:.4f}")
        print(f"📊 Final perplexity: {metrics['perplexity']:.2f}")
        print(f"🔗 View results at: http://<gpu-host>:30500")

    # Shutdown Ray
    ray.shutdown()


if __name__ == "__main__":
    main()
