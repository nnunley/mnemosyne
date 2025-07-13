#!/usr/bin/env python3
"""Local training with full monitoring stack"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# Load environment
from dotenv import load_dotenv

load_dotenv(".env.cluster")

print("🚀 Local Training with Full Monitoring")
print("=" * 50)

# Setup MLflow
try:
    import mlflow

    os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30933"
    os.environ["AWS_ACCESS_KEY_ID"] = "any"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

    mlflow.set_tracking_uri("http://<gpu-host>:30500")
    mlflow.set_experiment("local-production-training")
    mlflow.start_run()
    print("✅ MLflow connected")
    MLFLOW_AVAILABLE = True
except Exception as e:
    print(f"❌ MLflow error: {e}")
    MLFLOW_AVAILABLE = False

# Model configuration
config = {
    "vocab_size": 10000,
    "d_model": 256,
    "n_heads": 8,
    "n_layers": 4,
    "seq_length": 128,
    "batch_size": 32,
    "num_steps": 100,
    "learning_rate": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

print(f"\n📊 Configuration:")
for k, v in config.items():
    print(f"  {k}: {v}")

if MLFLOW_AVAILABLE:
    mlflow.log_params(config)


# Create model
class SimpleTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        encoder_layer = nn.TransformerEncoderLayer(
            config["d_model"], config["n_heads"], batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, config["n_layers"])
        self.output = nn.Linear(config["d_model"], config["vocab_size"])

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        return self.output(x)


# Initialize
device = torch.device(config["device"])
model = SimpleTransformer(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
criterion = nn.CrossEntropyLoss()

print(f"\n🏃 Starting training on {device}...")
print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Training loop
start_time = time.time()
for step in range(config["num_steps"]):
    # Generate synthetic data
    inputs = torch.randint(
        1, config["vocab_size"], (config["batch_size"], config["seq_length"])
    ).to(device)
    targets = torch.randint(
        1, config["vocab_size"], (config["batch_size"], config["seq_length"])
    ).to(device)

    # Forward pass
    step_start = time.time()
    outputs = model(inputs)
    loss = criterion(outputs.reshape(-1, config["vocab_size"]), targets.reshape(-1))

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    step_time = time.time() - step_start

    # Calculate metrics
    with torch.no_grad():
        perplexity = torch.exp(loss).item()
        predictions = torch.argmax(outputs, dim=-1)
        accuracy = (predictions == targets).float().mean().item()

    # Log metrics
    metrics = {
        "loss": loss.item(),
        "perplexity": perplexity,
        "accuracy": accuracy,
        "grad_norm": grad_norm.item(),
        "step_time": step_time,
        "tokens_per_sec": (config["batch_size"] * config["seq_length"]) / step_time,
    }

    if MLFLOW_AVAILABLE:
        for k, v in metrics.items():
            mlflow.log_metric(k, v, step=step)

    # Progress update
    if step % 10 == 0:
        elapsed = time.time() - start_time
        print(
            f"Step {step:3d}/{config['num_steps']} | "
            f"Loss: {loss.item():.4f} | "
            f"PPL: {perplexity:.2f} | "
            f"Acc: {accuracy:.3f} | "
            f"Time: {elapsed:.1f}s"
        )

# Final summary
total_time = time.time() - start_time
final_metrics = {
    "total_time": total_time,
    "avg_tokens_per_sec": (config["num_steps"] * config["batch_size"] * config["seq_length"])
    / total_time,
    "final_loss": loss.item(),
    "final_perplexity": perplexity,
    "final_accuracy": accuracy,
}

if MLFLOW_AVAILABLE:
    mlflow.log_metrics(final_metrics)
    mlflow.end_run()

print(f"\n✅ Training completed!")
print(f"📊 Final Results:")
print(f"   - Loss: {loss.item():.4f}")
print(f"   - Perplexity: {perplexity:.2f}")
print(f"   - Accuracy: {accuracy:.3f}")
print(f"   - Total time: {total_time:.1f}s")
print(f"   - Avg tokens/sec: {final_metrics['avg_tokens_per_sec']:.1f}")
print(f"\n📈 View results at: http://<gpu-host>:30500")
