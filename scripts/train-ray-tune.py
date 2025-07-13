#!/usr/bin/env python3
"""
Ray Tune hyperparameter optimization with distributed training
Uses Ray for both distributed training and hyperparameter search
"""

import os
import sys
import time
from datetime import datetime
from typing import Any, Dict

# MLflow integration
import mlflow
import numpy as np

# Ray imports
import ray
import torch
import torch.nn as nn

# Load environment
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from ray import train, tune
from ray.train import Checkpoint
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

load_dotenv(".env.cluster")

print("🚀 Ray Tune Hyperparameter Optimization")
print("=" * 50)

# Configuration
RAY_CLIENT_URL = os.getenv("RAY_CLIENT_URL", "ray://<gpu-host>:30004")
MLFLOW_URI = "http://<gpu-host>:30500"
NUM_SAMPLES = 10  # Number of hyperparameter combinations to try
MAX_EPOCHS = 50
GPUS_PER_TRIAL = 0  # Set to 1 if GPUs available


# Model definition
class DiffusionTransformer(nn.Module):
    """Simple transformer for diffusion training experiments"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["d_model"],
            nhead=config["n_heads"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config["n_layers"])

        self.output = nn.Linear(config["d_model"], config["vocab_size"])

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        return self.output(x)


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_acc = 0
    num_batches = 0

    for batch_idx in range(100):  # Synthetic data for now
        # Generate synthetic batch
        batch_size = dataloader["batch_size"]
        seq_length = dataloader["seq_length"]
        vocab_size = dataloader["vocab_size"]

        inputs = torch.randint(1, vocab_size, (batch_size, seq_length)).to(device)
        targets = torch.randint(1, vocab_size, (batch_size, seq_length)).to(device)

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Metrics
        with torch.no_grad():
            predictions = torch.argmax(outputs, dim=-1)
            accuracy = (predictions == targets).float().mean()

        total_loss += loss.item()
        total_acc += accuracy.item()
        num_batches += 1

    return {
        "loss": total_loss / num_batches,
        "accuracy": total_acc / num_batches,
        "perplexity": np.exp(total_loss / num_batches),
    }


def train_model(config: Dict[str, Any]):
    """Training function for Ray Tune"""

    # Setup MLflow within the Ray worker
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("ray-tune-optimization")

    # Start MLflow run
    with mlflow.start_run(nested=True):
        # Log hyperparameters
        mlflow.log_params(config)

        # Setup device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create model
        model = DiffusionTransformer(config).to(device)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        mlflow.log_param("num_parameters", num_params)

        # Optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )

        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

        # Loss function
        criterion = nn.CrossEntropyLoss()

        # Synthetic dataloader config
        dataloader = {
            "batch_size": config["batch_size"],
            "seq_length": config["seq_length"],
            "vocab_size": config["vocab_size"],
        }

        # Training loop
        for epoch in range(MAX_EPOCHS):
            # Train epoch
            metrics = train_epoch(model, dataloader, optimizer, criterion, device)

            # Add epoch to metrics
            metrics["epoch"] = epoch
            metrics["learning_rate"] = scheduler.get_last_lr()[0]

            # Log to MLflow
            for key, value in metrics.items():
                mlflow.log_metric(key, value, step=epoch)

            # Report to Ray Tune
            train.report(metrics)

            # Step scheduler
            scheduler.step()

            # Early stopping based on loss
            if metrics["loss"] < 0.1:
                print(f"Early stopping at epoch {epoch}")
                break

        # Save final model
        mlflow.pytorch.log_model(model, "model")


def main():
    # Initialize Ray
    print(f"🔗 Connecting to Ray at {RAY_CLIENT_URL}")
    try:
        ray.init(address=RAY_CLIENT_URL, ignore_reinit_error=True)
        print(f"✅ Ray connected: {ray.cluster_resources()}")
    except Exception as e:
        print(f"⚠️  Ray connection failed: {e}")
        print("💡 Running in local mode")
        ray.init(ignore_reinit_error=True)

    # Hyperparameter search space
    search_space = {
        # Model architecture
        "d_model": tune.choice([128, 256, 512]),
        "n_heads": tune.choice([4, 8]),
        "n_layers": tune.choice([2, 4, 6]),
        "d_ff": tune.choice([512, 1024, 2048]),
        "dropout": tune.uniform(0.1, 0.5),
        # Training hyperparameters
        "learning_rate": tune.loguniform(1e-5, 1e-2),
        "batch_size": tune.choice([16, 32, 64]),
        "weight_decay": tune.loguniform(1e-5, 1e-2),
        # Fixed parameters
        "vocab_size": 10000,
        "seq_length": 128,
    }

    # Scheduler for early stopping
    scheduler = ASHAScheduler(
        metric="loss", mode="min", max_t=MAX_EPOCHS, grace_period=10, reduction_factor=2
    )

    # Optuna search algorithm
    search_alg = OptunaSearch(metric="loss", mode="min")

    # Run hyperparameter search
    print("\n🔍 Starting hyperparameter search...")
    print(f"   - Samples: {NUM_SAMPLES}")
    print(f"   - Max epochs per trial: {MAX_EPOCHS}")
    print(f"   - GPUs per trial: {GPUS_PER_TRIAL}")

    analysis = tune.run(
        train_model,
        config=search_space,
        num_samples=NUM_SAMPLES,
        scheduler=scheduler,
        search_alg=search_alg,
        resources_per_trial={"cpu": 2, "gpu": GPUS_PER_TRIAL},
        verbose=1,
        name="diffusion_hpo",
    )

    # Get best hyperparameters
    best_config = analysis.get_best_config(metric="loss", mode="min")
    best_result = analysis.get_best_trial().last_result

    print("\n✅ Hyperparameter optimization complete!")
    print(f"\n📊 Best configuration:")
    for key, value in best_config.items():
        print(f"   {key}: {value}")

    print(f"\n🏆 Best results:")
    print(f"   Loss: {best_result['loss']:.4f}")
    print(f"   Accuracy: {best_result['accuracy']:.3f}")
    print(f"   Perplexity: {best_result['perplexity']:.2f}")

    # Save results
    results = {
        "best_config": best_config,
        "best_loss": best_result["loss"],
        "best_accuracy": best_result["accuracy"],
        "best_perplexity": best_result["perplexity"],
        "num_trials": len(analysis.trials),
        "total_time": analysis.stats()["total_time_s"],
    }

    # Log final results to MLflow
    mlflow.set_experiment("ray-tune-summary")
    with mlflow.start_run():
        mlflow.log_params(best_config)
        mlflow.log_metrics(
            {
                "best_loss": best_result["loss"],
                "best_accuracy": best_result["accuracy"],
                "best_perplexity": best_result["perplexity"],
                "num_trials": len(analysis.trials),
                "total_time_seconds": analysis.stats()["total_time_s"],
            }
        )

    print(f"\n📈 View results at:")
    print(f"   MLflow: {MLFLOW_URI}")
    print(f"   Ray Dashboard: http://<gpu-host>:30268")

    # Shutdown Ray
    ray.shutdown()


if __name__ == "__main__":
    main()
