#!/usr/bin/env python3
"""Full training script with all monitoring systems and larger dataset"""

import json
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import ray
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add infrastructure to path
sys.path.append("/app")

# Initialize Ray
ray.init()

print("🚀 Ray initialized with full monitoring!")
print(f"Available resources: {ray.cluster_resources()}")

# Try to import all tracking systems
TRACKING_SYSTEMS = {}

# 1. SeaweedFS Storage
try:
    from infrastructure.seaweedfs_storage import SeaweedFSStorage

    TRACKING_SYSTEMS["seaweedfs"] = SeaweedFSStorage()
    print("✅ SeaweedFS storage initialized")
except Exception as e:
    print(f"⚠️  SeaweedFS not available: {e}")

# 2. Aim
try:
    from aim import Run

    TRACKING_SYSTEMS["aim"] = None  # Will initialize per experiment
    print("✅ Aim available")
except ImportError:
    print("⚠️  Aim not installed. Run: pip install aim")

# 3. MLflow
try:
    import mlflow

    TRACKING_SYSTEMS["mlflow"] = None  # Will initialize per experiment
    print("✅ MLflow available")
except ImportError:
    print("⚠️  MLflow not installed. Run: pip install mlflow")

# 4. Weights & Biases (if available)
try:
    import wandb

    TRACKING_SYSTEMS["wandb"] = None  # Will initialize if API key available
    print("✅ W&B available")
except ImportError:
    print("⚠️  W&B not installed. Run: pip install wandb")


class LargeTextDataset(Dataset):
    """Large synthetic text dataset for language modeling"""

    def __init__(self, size=100000, seq_length=512, vocab_size=50000):
        self.size = size
        self.seq_length = seq_length
        self.vocab_size = vocab_size

        # Simulate different data patterns
        self.patterns = [
            lambda: torch.randint(0, vocab_size, (seq_length,)),  # Random
            lambda: torch.cat(
                [
                    torch.tensor([1] * (seq_length // 2)),
                    torch.randint(0, vocab_size, (seq_length // 2,)),
                ]
            ),  # Pattern
            lambda: torch.sort(torch.randint(0, vocab_size, (seq_length,)))[0],  # Sorted
        ]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Use different patterns for variety
        pattern_idx = idx % len(self.patterns)
        tokens = self.patterns[pattern_idx]()

        # Add some structure - next token prediction target
        target = torch.cat([tokens[1:], torch.tensor([0])])  # Shift by 1

        return tokens, target


class UnifiedMetricsLogger:
    """Unified logger for all tracking systems"""

    def __init__(self, experiment_name):
        self.experiment_name = experiment_name
        self.start_time = time.time()
        self.step_count = 0
        self.loggers = {}

        # Initialize SeaweedFS
        if "seaweedfs" in TRACKING_SYSTEMS and TRACKING_SYSTEMS["seaweedfs"]:
            self.loggers["seaweedfs"] = {"storage": TRACKING_SYSTEMS["seaweedfs"], "metrics": []}

        # Initialize Aim
        if "aim" in TRACKING_SYSTEMS:
            try:
                self.loggers["aim"] = Run(
                    repo="aim://aim-server.aim-tracking.svc.cluster.local:53800",
                    experiment=experiment_name,
                )
                print("✅ Connected to Aim server")
            except Exception as e:
                print(f"⚠️  Could not connect to Aim: {e}")

        # Initialize MLflow
        if "mlflow" in TRACKING_SYSTEMS:
            try:
                import mlflow

                os.environ[
                    "MLFLOW_S3_ENDPOINT_URL"
                ] = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
                os.environ["AWS_ACCESS_KEY_ID"] = "any"
                os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

                mlflow.set_tracking_uri("http://mlflow-server.mlflow.svc.cluster.local:5000")
                mlflow.set_experiment(experiment_name)
                mlflow.start_run()
                self.loggers["mlflow"] = mlflow
                print("✅ Connected to MLflow server")
            except Exception as e:
                print(f"⚠️  Could not connect to MLflow: {e}")

        # Initialize W&B if API key available
        if "wandb" in TRACKING_SYSTEMS and os.getenv("WANDB_API_KEY"):
            try:
                import wandb

                wandb.init(project="diffusion-training", name=experiment_name)
                self.loggers["wandb"] = wandb
                print("✅ Connected to Weights & Biases")
            except Exception as e:
                print(f"⚠️  Could not connect to W&B: {e}")

    def log_params(self, params_dict):
        """Log parameters to all systems"""
        # Aim
        if "aim" in self.loggers:
            for key, value in params_dict.items():
                self.loggers["aim"][key] = value

        # MLflow
        if "mlflow" in self.loggers:
            self.loggers["mlflow"].log_params(params_dict)

        # W&B
        if "wandb" in self.loggers:
            self.loggers["wandb"].config.update(params_dict)

    def log_metrics(self, metrics_dict, step=None):
        """Log metrics to all systems"""
        if step is None:
            step = self.step_count
        self.step_count += 1

        # Add timestamp
        metrics_with_time = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_time": time.time() - self.start_time,
            "step": step,
            **metrics_dict,
        }

        # SeaweedFS
        if "seaweedfs" in self.loggers:
            self.loggers["seaweedfs"]["metrics"].append(metrics_with_time)

        # Aim
        if "aim" in self.loggers:
            for key, value in metrics_dict.items():
                if isinstance(value, (int, float)):
                    self.loggers["aim"].track(value, name=key, step=step)

        # MLflow
        if "mlflow" in self.loggers:
            for key, value in metrics_dict.items():
                if isinstance(value, (int, float)):
                    self.loggers["mlflow"].log_metric(key, value, step=step)

        # W&B
        if "wandb" in self.loggers:
            self.loggers["wandb"].log(metrics_dict, step=step)

        # Console output
        metrics_str = ", ".join(
            [
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in metrics_dict.items()
                if k != "timestamp"
            ]
        )
        print(f"[Step {step}] {metrics_str}")

    def save_checkpoint(self, model_state, epoch):
        """Save model checkpoint"""
        if "seaweedfs" in self.loggers:
            try:
                path = self.loggers["seaweedfs"]["storage"].save_checkpoint(
                    model_state, epoch, self.experiment_name
                )
                print(f"💾 Checkpoint saved to SeaweedFS: {path}")
            except Exception as e:
                print(f"❌ Failed to save checkpoint: {e}")

        if "mlflow" in self.loggers:
            # MLflow model logging would go here
            pass

    def finalize(self):
        """Finalize all logging systems"""
        # Save final SeaweedFS metrics
        if "seaweedfs" in self.loggers:
            try:
                path = self.loggers["seaweedfs"]["storage"].save_metrics(
                    self.loggers["seaweedfs"]["metrics"], self.experiment_name
                )
                print(f"📊 Metrics saved to SeaweedFS: {path}")
            except Exception as e:
                print(f"❌ Failed to save metrics: {e}")

        # Close Aim
        if "aim" in self.loggers:
            self.loggers["aim"].close()

        # End MLflow run
        if "mlflow" in self.loggers:
            mlflow.end_run()

        # Finish W&B
        if "wandb" in self.loggers:
            self.loggers["wandb"].finish()


# Simple transformer model for testing
class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size=50000, d_model=512, nhead=8, num_layers=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, 512, d_model))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, batch_first=True), num_layers=num_layers
        )
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoding[:, : x.size(1), :]
        x = self.transformer(x)
        return self.output(x)


@ray.remote(num_gpus=0.5 if ray.cluster_resources().get("GPU", 0) > 0 else 0)
def train_on_batch(batch_data, model_state, step, learning_rate):
    """Train on a single batch"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Recreate model and load state
    model = SimpleTransformer().to(device)
    if model_state:
        model.load_state_dict(model_state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Unpack batch
    inputs, targets = batch_data
    inputs, targets = inputs.to(device), targets.to(device)

    # Training step
    start_time = time.time()

    outputs = model(inputs)
    loss = nn.functional.cross_entropy(outputs.reshape(-1, outputs.size(-1)), targets.reshape(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    compute_time = time.time() - start_time

    # Metrics
    metrics = {
        "loss": float(loss.item()),
        "compute_time": compute_time,
        "samples_per_sec": inputs.size(0) / compute_time,
        "tokens_per_sec": inputs.numel() / compute_time,
    }

    # GPU metrics
    if torch.cuda.is_available():
        metrics.update(
            {
                "gpu_memory_mb": torch.cuda.memory_allocated(0) / 1e6,
                "gpu_memory_reserved_mb": torch.cuda.memory_reserved(0) / 1e6,
            }
        )

    return model.state_dict(), metrics


def main():
    # Experiment configuration
    experiment_name = f"large_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Training hyperparameters (larger scale)
    config = {
        "dataset_size": 100000,  # 100K samples
        "batch_size": 64,  # Larger batches
        "seq_length": 512,  # Longer sequences
        "vocab_size": 50000,  # Larger vocabulary
        "num_epochs": 5,  # More epochs
        "learning_rate": 0.0001,
        "warmup_steps": 1000,
        "num_workers": 4,
    }

    print(f"\n📊 Large-Scale Training Configuration:")
    for key, value in config.items():
        print(f"  - {key}: {value:,}" if isinstance(value, int) else f"  - {key}: {value}")

    # Initialize unified logger
    logger = UnifiedMetricsLogger(experiment_name)
    logger.log_params(config)

    # Create large dataset
    print(f"\n📚 Creating large dataset...")
    dataset = LargeTextDataset(
        size=config["dataset_size"],
        seq_length=config["seq_length"],
        vocab_size=config["vocab_size"],
    )

    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,  # Ray handles parallelism
    )

    # Log initial state
    logger.log_metrics(
        {
            "event": "training_started",
            "num_nodes": len(ray.nodes()),
            "num_gpus": ray.cluster_resources().get("GPU", 0),
            "total_samples": len(dataset),
            "total_steps": len(dataloader) * config["num_epochs"],
        }
    )

    # Initialize model state
    model_state = None
    global_step = 0

    print("\n🏃 Starting large-scale distributed training...")

    for epoch in range(config["num_epochs"]):
        epoch_start = time.time()
        epoch_losses = []

        for batch_idx, batch_data in enumerate(dataloader):
            # Learning rate schedule (with warmup)
            if global_step < config["warmup_steps"]:
                lr = config["learning_rate"] * (global_step / config["warmup_steps"])
            else:
                lr = config["learning_rate"] * (0.9 ** (epoch))

            # Train on batch
            model_state, metrics = ray.get(
                train_on_batch.remote(batch_data, model_state, global_step, lr)
            )

            # Log batch metrics
            logger.log_metrics(
                {
                    "epoch": epoch,
                    "batch": batch_idx,
                    "loss": metrics["loss"],
                    "learning_rate": lr,
                    "compute_time": metrics["compute_time"],
                    "samples_per_sec": metrics["samples_per_sec"],
                    "tokens_per_sec": metrics["tokens_per_sec"],
                    **{k: v for k, v in metrics.items() if k.startswith("gpu_")},
                },
                step=global_step,
            )

            epoch_losses.append(metrics["loss"])
            global_step += 1

            # Periodic checkpoint
            if global_step % 1000 == 0:
                logger.save_checkpoint(model_state, epoch)

        # Epoch summary
        epoch_time = time.time() - epoch_start
        avg_loss = np.mean(epoch_losses)
        total_samples = len(dataloader) * config["batch_size"]

        logger.log_metrics(
            {
                "epoch_end": epoch,
                "epoch_loss": avg_loss,
                "epoch_time": epoch_time,
                "epoch_samples_per_sec": total_samples / epoch_time,
                "epoch_tokens_per_sec": total_samples * config["seq_length"] / epoch_time,
            }
        )

        print(f"\n✅ Epoch {epoch + 1}/{config['num_epochs']} completed:")
        print(f"   - Average loss: {avg_loss:.4f}")
        print(f"   - Time: {epoch_time:.2f}s")
        print(f"   - Throughput: {total_samples / epoch_time:.1f} samples/sec")
        print(
            f"   - Token rate: {total_samples * config['seq_length'] / epoch_time:.1f} tokens/sec"
        )

    # Final metrics
    logger.log_metrics(
        {
            "event": "training_completed",
            "final_loss": avg_loss,
            "total_steps": global_step,
            "total_time": time.time() - logger.start_time,
        }
    )

    # Save final checkpoint
    logger.save_checkpoint(model_state, config["num_epochs"])

    # Finalize all logging systems
    logger.finalize()

    print("\n🎉 Training completed successfully!")
    print(f"📊 Check your metrics at:")
    print(f"  - Grafana: http://<gpu-host>:30300")
    print(f"  - Aim: http://<gpu-host>:30480")
    print(f"  - MLflow: http://<gpu-host>:30500")


if __name__ == "__main__":
    main()
