#!/usr/bin/env python3
"""Training script with proper Ray configuration for Kubernetes"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# Load environment variables
from dotenv import load_dotenv

load_dotenv(".env.cluster")

print("🚀 Training with Ray + MLflow + Kubernetes")
print("=" * 50)

# Configure Ray with proper Kubernetes service discovery
RAY_CLIENT_URL = os.getenv("RAY_CLIENT_URL", "ray://<gpu-host>:30001")
RAY_DASHBOARD_URL = os.getenv("RAY_DASHBOARD_URL", "http://<gpu-host>:30265")

print(f"Ray Client URL: {RAY_CLIENT_URL}")
print(f"Ray Dashboard: {RAY_DASHBOARD_URL}")

# Initialize Ray
RAY_AVAILABLE = False
try:
    import ray

    # Try connecting to Ray cluster
    ray.init(address=RAY_CLIENT_URL, ignore_reinit_error=True)
    print(f"✅ Ray connected: {ray.cluster_resources()}")
    RAY_AVAILABLE = True
except Exception as e:
    print(f"⚠️  Ray connection failed: {e}")
    print("   Falling back to local execution")
    RAY_AVAILABLE = False


# Enhanced logger with multiple backends
class KubernetesLogger:
    def __init__(self, experiment_name="k8s-training"):
        self.experiment_name = experiment_name
        self.start_time = time.time()
        self.loggers = {}

        # MLflow (always available)
        self._setup_mlflow()

        # Try to setup Aim via HTTP API (since we can't install the client)
        self._setup_aim_http()

        print(f"🎯 Experiment: {experiment_name}")

    def _setup_mlflow(self):
        try:
            import mlflow

            # Use external endpoints since we're running locally
            os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30933"
            os.environ["AWS_ACCESS_KEY_ID"] = "any"
            os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

            mlflow.set_tracking_uri("http://<gpu-host>:30500")
            mlflow.set_experiment(self.experiment_name)
            mlflow.start_run()
            self.loggers["mlflow"] = mlflow
            print("✅ MLflow connected")
        except Exception as e:
            print(f"❌ MLflow setup failed: {e}")

    def _setup_aim_http(self):
        """Setup Aim via HTTP API calls instead of client library"""
        try:
            import json

            import requests

            # Test Aim server connectivity
            aim_url = "http://<gpu-host>:30480"
            response = requests.get(f"{aim_url}/api/runs", timeout=5)

            if response.status_code == 200:
                self.loggers["aim_http"] = {
                    "base_url": aim_url,
                    "session": requests.Session(),
                    "run_id": f"run_{int(time.time())}",
                }
                print("✅ Aim HTTP API connected")
            else:
                print(f"⚠️  Aim HTTP API returned {response.status_code}")
        except Exception as e:
            print(f"⚠️  Aim HTTP API failed: {e}")

    def log_params(self, params):
        # MLflow
        if "mlflow" in self.loggers:
            self.loggers["mlflow"].log_params(params)

        # Aim via HTTP (simplified)
        if "aim_http" in self.loggers:
            try:
                # This is a simplified approach - in reality Aim's API is more complex
                print(f"📝 Would log params to Aim: {params}")
            except Exception as e:
                print(f"⚠️  Aim HTTP log params failed: {e}")

    def log_metrics(self, metrics, step=None):
        # Add timing
        enhanced_metrics = {
            **metrics,
            "elapsed_time": time.time() - self.start_time,
            "timestamp": datetime.now().isoformat(),
        }

        # MLflow
        if "mlflow" in self.loggers:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.loggers["mlflow"].log_metric(key, value, step=step)

        # Aim via HTTP (simplified logging)
        if "aim_http" in self.loggers:
            print(f"📊 Would log to Aim at step {step}: {metrics}")

        # Console output
        metrics_str = ", ".join(
            [
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in metrics.items()
                if k not in ["timestamp"]
            ]
        )
        print(f"[Step {step or 0}] {metrics_str}")

    def finalize(self):
        if "mlflow" in self.loggers:
            self.loggers["mlflow"].end_run()
        print("📊 Training session finalized")


# Distributed training function
def train_batch_distributed(batch_data, model_state, step, config):
    """Training function that can be run locally or via Ray"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create model
    model = nn.Sequential(
        nn.Embedding(config["vocab_size"], config["d_model"]),
        nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                config["d_model"],
                config["n_heads"],
                batch_first=True,
                dropout=config.get("dropout", 0.1),
            ),
            num_layers=config["n_layers"],
        ),
        nn.Linear(config["d_model"], config["vocab_size"]),
    ).to(device)

    if model_state:
        model.load_state_dict(model_state)

    # Optimizer with weight decay
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
    )

    # Unpack batch
    inputs, targets = batch_data
    inputs, targets = inputs.to(device), targets.to(device)

    # Training step with timing
    start_time = time.time()

    # Forward pass
    outputs = model(inputs)
    loss = nn.functional.cross_entropy(
        outputs.reshape(-1, outputs.size(-1)),
        targets.reshape(-1),
        ignore_index=0,  # Ignore padding tokens
    )

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    compute_time = time.time() - start_time

    # Calculate additional metrics
    with torch.no_grad():
        perplexity = torch.exp(loss).item()

        # Accuracy (top-1)
        predictions = torch.argmax(outputs, dim=-1)
        mask = targets != 0  # Ignore padding
        accuracy = (predictions == targets)[mask].float().mean().item()

    metrics = {
        "loss": float(loss.item()),
        "perplexity": perplexity,
        "accuracy": accuracy,
        "grad_norm": float(grad_norm),
        "compute_time": compute_time,
        "samples_per_sec": inputs.size(0) / compute_time,
        "tokens_per_sec": inputs.numel() / compute_time,
        "learning_rate": config["learning_rate"],
        "device": str(device),
    }

    # GPU metrics if available
    if torch.cuda.is_available():
        metrics.update(
            {
                "gpu_memory_allocated_mb": torch.cuda.memory_allocated() / 1e6,
                "gpu_memory_reserved_mb": torch.cuda.memory_reserved() / 1e6,
            }
        )

    return model.state_dict(), metrics


# Make it a Ray remote function if Ray is available
if RAY_AVAILABLE:
    train_batch_ray = ray.remote(
        num_gpus=0.5 if ray.cluster_resources().get("GPU", 0) > 0 else 0, num_cpus=1
    )(train_batch_distributed)
else:
    train_batch_ray = None


# Dataset class
class AdvancedSyntheticDataset(torch.utils.data.Dataset):
    """Advanced synthetic dataset with realistic patterns"""

    def __init__(self, size=10000, seq_length=128, vocab_size=10000):
        self.size = size
        self.seq_length = seq_length
        self.vocab_size = vocab_size

        # Special tokens
        self.pad_token = 0
        self.bos_token = 1
        self.eos_token = 2

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Generate sequence with some structure
        seq = [self.bos_token]

        # Add content tokens
        for _ in range(self.seq_length - 2):
            # Use zipfian distribution for more realistic token frequencies
            token = np.random.zipf(1.5) + 3  # Start after special tokens
            if token >= self.vocab_size:
                token = np.random.randint(3, min(100, self.vocab_size))
            seq.append(token)

        seq.append(self.eos_token)

        # Pad if necessary
        while len(seq) < self.seq_length:
            seq.append(self.pad_token)

        tokens = torch.tensor(seq[: self.seq_length], dtype=torch.long)

        # Target is shifted by one position
        targets = torch.cat([tokens[1:], torch.tensor([self.pad_token])])

        return tokens, targets


def main():
    # Training configuration
    config = {
        "vocab_size": 10000,
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 4,
        "seq_length": 128,
        "batch_size": 16,  # Smaller for stability
        "num_epochs": 2,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "dropout": 0.1,
        "dataset_size": 1000,  # Smaller for testing
        "warmup_steps": 100,
        "grad_clip": 1.0,
    }

    print(f"\n📊 Training Configuration:")
    for key, value in config.items():
        print(f"  - {key}: {value}")

    # Initialize logger
    experiment_name = f"k8s_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger = KubernetesLogger(experiment_name)
    logger.log_params(config)

    # Create dataset
    print(f"\n📚 Creating dataset...")
    dataset = AdvancedSyntheticDataset(
        size=config["dataset_size"],
        seq_length=config["seq_length"],
        vocab_size=config["vocab_size"],
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,  # Keep simple for Ray
        pin_memory=torch.cuda.is_available(),
    )

    print(f"✅ Dataset ready: {len(dataset)} samples, {len(dataloader)} batches")

    # Training loop
    model_state = None
    global_step = 0

    # Log initial state
    logger.log_metrics(
        {
            "event": "training_started",
            "ray_available": RAY_AVAILABLE,
            "dataset_size": len(dataset),
            "total_steps": len(dataloader) * config["num_epochs"],
            "ray_resources": str(ray.cluster_resources()) if RAY_AVAILABLE else "local",
        }
    )

    print(f"\n🏃 Starting training (Ray: {'✅' if RAY_AVAILABLE else '❌'})...")

    for epoch in range(config["num_epochs"]):
        epoch_start = time.time()
        epoch_metrics = []

        for batch_idx, batch_data in enumerate(dataloader):
            # Learning rate schedule
            if global_step < config["warmup_steps"]:
                lr_scale = global_step / config["warmup_steps"]
            else:
                lr_scale = 0.5 ** (global_step // 500)  # Decay every 500 steps

            config_with_lr = {**config, "learning_rate": config["learning_rate"] * lr_scale}

            # Train batch
            if RAY_AVAILABLE and train_batch_ray:
                try:
                    model_state, metrics = ray.get(
                        train_batch_ray.remote(batch_data, model_state, global_step, config_with_lr)
                    )
                    metrics["execution"] = "ray"
                except Exception as e:
                    print(f"⚠️  Ray execution failed: {e}, falling back to local")
                    model_state, metrics = train_batch_distributed(
                        batch_data, model_state, global_step, config_with_lr
                    )
                    metrics["execution"] = "local_fallback"
            else:
                model_state, metrics = train_batch_distributed(
                    batch_data, model_state, global_step, config_with_lr
                )
                metrics["execution"] = "local"

            # Log metrics
            metrics["epoch"] = epoch
            metrics["batch"] = batch_idx
            logger.log_metrics(metrics, step=global_step)

            epoch_metrics.append(metrics)
            global_step += 1

            # Progress update
            if batch_idx % 10 == 0:
                progress = (batch_idx / len(dataloader)) * 100
                print(
                    f"  Epoch {epoch+1}/{config['num_epochs']}, "
                    f"Batch {batch_idx}/{len(dataloader)} ({progress:.1f}%), "
                    f"Loss: {metrics['loss']:.4f}, "
                    f"PPL: {metrics['perplexity']:.2f}, "
                    f"Acc: {metrics['accuracy']:.3f}"
                )

        # Epoch summary
        epoch_time = time.time() - epoch_start
        avg_loss = np.mean([m["loss"] for m in epoch_metrics])
        avg_perplexity = np.mean([m["perplexity"] for m in epoch_metrics])
        avg_accuracy = np.mean([m["accuracy"] for m in epoch_metrics])

        epoch_summary = {
            "epoch_completed": epoch + 1,
            "epoch_avg_loss": avg_loss,
            "epoch_avg_perplexity": avg_perplexity,
            "epoch_avg_accuracy": avg_accuracy,
            "epoch_time": epoch_time,
            "epoch_samples_per_sec": len(dataloader) * config["batch_size"] / epoch_time,
        }

        logger.log_metrics(epoch_summary, step=global_step)

        print(f"\n✅ Epoch {epoch + 1} Summary:")
        print(f"   - Loss: {avg_loss:.4f} → Perplexity: {avg_perplexity:.2f}")
        print(f"   - Accuracy: {avg_accuracy:.3f}")
        print(f"   - Time: {epoch_time:.1f}s")
        print(
            f"   - Throughput: {len(dataloader) * config['batch_size'] / epoch_time:.1f} samples/sec"
        )

    # Final metrics
    final_metrics = {
        "training_completed": True,
        "final_loss": avg_loss,
        "final_perplexity": avg_perplexity,
        "final_accuracy": avg_accuracy,
        "total_steps": global_step,
        "total_time": time.time() - logger.start_time,
        "avg_step_time": (time.time() - logger.start_time) / global_step,
    }

    logger.log_metrics(final_metrics)
    logger.finalize()

    print(f"\n🎉 Training completed!")
    print(f"📊 Final Results:")
    print(f"   - Loss: {avg_loss:.4f}")
    print(f"   - Perplexity: {avg_perplexity:.2f}")
    print(f"   - Accuracy: {avg_accuracy:.3f}")
    print(f"   - Total Steps: {global_step}")
    print(f"\n📈 View results:")
    print(f"   - MLflow: http://<gpu-host>:30500")
    print(f"   - Ray Dashboard: {RAY_DASHBOARD_URL}")
    print(f"   - Aim UI: http://<gpu-host>:30480")


if __name__ == "__main__":
    main()
