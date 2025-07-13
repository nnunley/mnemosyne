#!/usr/bin/env python3
"""
Distributed training script that works with Python version mismatch
Falls back to data parallel training if Ray is not available
"""

import os
import sys
import time
from datetime import datetime

# MLflow
import mlflow
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

# Load environment
from dotenv import load_dotenv
from torch.nn.parallel import DataParallel

load_dotenv(".env.cluster")

print("🚀 Distributed Training with MLflow")
print("=" * 50)

# Try Ray but don't fail if version mismatch
RAY_AVAILABLE = False
try:
    import ray

    RAY_CLIENT_URL = os.getenv("RAY_CLIENT_URL", "ray://<gpu-host>:30004")
    ray.init(address=RAY_CLIENT_URL, ignore_reinit_error=True)
    print(f"✅ Ray connected: {ray.cluster_resources()}")
    RAY_AVAILABLE = True
except Exception as e:
    print(f"⚠️  Ray not available: {e}")
    print("   Using local DataParallel training instead")

# MLflow setup
MLFLOW_URI = "http://<gpu-host>:30500"
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("distributed-training")

# Model configuration
config = {
    "model_type": "diffusion_transformer",
    "vocab_size": 10000,
    "d_model": 512,
    "n_heads": 8,
    "n_layers": 6,
    "d_ff": 2048,
    "seq_length": 128,
    "batch_size": 64,
    "num_epochs": 10,
    "num_steps_per_epoch": 500,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "dropout": 0.1,
    "gradient_accumulation_steps": 1,
    "distributed": RAY_AVAILABLE,
}


class DiffusionTransformer(nn.Module):
    """Transformer model for discrete diffusion"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Token embeddings
        self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.pos_encoding = nn.Parameter(torch.randn(1, config["seq_length"], config["d_model"]))

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["d_model"],
            nhead=config["n_heads"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, config["n_layers"])

        # Output projection
        self.layer_norm = nn.LayerNorm(config["d_model"])
        self.output = nn.Linear(config["d_model"], config["vocab_size"])

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, timestep=None):
        # Token embeddings
        x = self.embedding(x)

        # Add positional encoding
        x = x + self.pos_encoding[:, : x.size(1), :]

        # Transformer
        x = self.transformer(x)

        # Output
        x = self.layer_norm(x)
        return self.output(x)


def generate_synthetic_batch(config, device):
    """Generate synthetic data for training"""
    batch_size = config["batch_size"]
    seq_length = config["seq_length"]
    vocab_size = config["vocab_size"]

    # Random sequences
    inputs = torch.randint(1, vocab_size, (batch_size, seq_length)).to(device)
    targets = torch.randint(1, vocab_size, (batch_size, seq_length)).to(device)

    # Add some structure (optional - makes training more realistic)
    # Copy some tokens to create patterns
    for i in range(batch_size):
        if np.random.random() < 0.3:  # 30% chance of pattern
            pattern_len = np.random.randint(5, 20)
            pattern_start = np.random.randint(0, seq_length - pattern_len)
            targets[i, pattern_start : pattern_start + pattern_len] = inputs[
                i, pattern_start : pattern_start + pattern_len
            ]

    return inputs, targets


def train_epoch(model, config, optimizer, criterion, device, epoch):
    """Train for one epoch"""
    model.train()
    epoch_loss = 0
    epoch_acc = 0
    epoch_tokens = 0

    start_time = time.time()

    for step in range(config["num_steps_per_epoch"]):
        # Generate batch
        inputs, targets = generate_synthetic_batch(config, device)

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs.reshape(-1, config["vocab_size"]), targets.reshape(-1))

        # Backward pass
        loss = loss / config["gradient_accumulation_steps"]
        loss.backward()

        # Gradient accumulation
        if (step + 1) % config["gradient_accumulation_steps"] == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        # Metrics
        with torch.no_grad():
            predictions = torch.argmax(outputs, dim=-1)
            accuracy = (predictions == targets).float().mean()

            epoch_loss += loss.item() * config["gradient_accumulation_steps"]
            epoch_acc += accuracy.item()
            epoch_tokens += inputs.numel()

        # Progress logging
        if step % 50 == 0:
            elapsed = time.time() - start_time
            tokens_per_sec = epoch_tokens / elapsed
            print(
                f"  Step {step}/{config['num_steps_per_epoch']} | "
                f"Loss: {loss.item():.4f} | "
                f"Acc: {accuracy.item():.3f} | "
                f"Tokens/sec: {tokens_per_sec:.0f}"
            )

    # Epoch metrics
    epoch_time = time.time() - start_time
    avg_loss = epoch_loss / config["num_steps_per_epoch"]
    avg_acc = epoch_acc / config["num_steps_per_epoch"]
    perplexity = np.exp(avg_loss)

    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "perplexity": perplexity,
        "tokens_per_second": epoch_tokens / epoch_time,
        "epoch_time": epoch_time,
    }


def main():
    # Start MLflow run
    with mlflow.start_run():
        # Log configuration
        mlflow.log_params(config)

        # Setup device(s)
        if torch.cuda.is_available():
            device = torch.device("cuda")
            num_gpus = torch.cuda.device_count()
            print(f"🎮 Using {num_gpus} GPU(s)")
            config["device"] = f"cuda:{num_gpus}"
        else:
            device = torch.device("cpu")
            print("💻 Using CPU")
            config["device"] = "cpu"

        # Create model
        model = DiffusionTransformer(config)

        # Multi-GPU if available
        if torch.cuda.device_count() > 1:
            print(f"📊 Using DataParallel with {torch.cuda.device_count()} GPUs")
            model = DataParallel(model)

        model = model.to(device)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"📊 Model parameters: {num_params:,}")
        mlflow.log_param("num_parameters", num_params)

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
            betas=(0.9, 0.95),
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["num_epochs"] * config["num_steps_per_epoch"]
        )

        # Loss function
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Training loop
        print(f"\n🏃 Starting training for {config['num_epochs']} epochs...")
        print(f"   Batch size: {config['batch_size']}")
        print(f"   Steps per epoch: {config['num_steps_per_epoch']}")
        print(f"   Total steps: {config['num_epochs'] * config['num_steps_per_epoch']}")

        best_loss = float("inf")
        training_history = []

        for epoch in range(config["num_epochs"]):
            print(f"\n📈 Epoch {epoch + 1}/{config['num_epochs']}")

            # Train epoch
            metrics = train_epoch(model, config, optimizer, criterion, device, epoch)

            # Step scheduler
            scheduler.step()

            # Log metrics
            for key, value in metrics.items():
                mlflow.log_metric(key, value, step=epoch)

            # Save best model
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                if hasattr(model, "module"):
                    mlflow.pytorch.log_model(model.module, "best_model")
                else:
                    mlflow.pytorch.log_model(model, "best_model")

            # Print summary
            print(f"\n✅ Epoch {epoch + 1} complete:")
            print(f"   Loss: {metrics['loss']:.4f}")
            print(f"   Accuracy: {metrics['accuracy']:.3f}")
            print(f"   Perplexity: {metrics['perplexity']:.2f}")
            print(f"   Tokens/sec: {metrics['tokens_per_second']:.0f}")
            print(f"   Time: {metrics['epoch_time']:.1f}s")

            training_history.append(metrics)

        # Final summary
        print(f"\n🎉 Training complete!")
        print(f"📊 Final results:")
        print(f"   Best loss: {best_loss:.4f}")
        print(f"   Final accuracy: {training_history[-1]['accuracy']:.3f}")
        print(f"   Final perplexity: {training_history[-1]['perplexity']:.2f}")

        # Log final metrics
        mlflow.log_metrics(
            {
                "final_loss": training_history[-1]["loss"],
                "final_accuracy": training_history[-1]["accuracy"],
                "final_perplexity": training_history[-1]["perplexity"],
                "best_loss": best_loss,
                "total_training_time": sum(m["epoch_time"] for m in training_history),
            }
        )

        # Save final model
        if hasattr(model, "module"):
            mlflow.pytorch.log_model(model.module, "final_model")
        else:
            mlflow.pytorch.log_model(model, "final_model")

        print(f"\n📈 View results at: {MLFLOW_URI}")
        print(f"   Run ID: {mlflow.active_run().info.run_id}")

    # Cleanup
    if RAY_AVAILABLE:
        ray.shutdown()


if __name__ == "__main__":
    main()
