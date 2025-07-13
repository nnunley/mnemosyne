#!/usr/bin/env python3
"""Enhanced training script with SeaweedFS storage and larger dataset"""

import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import ray
import torch
from torch.utils.data import DataLoader, Dataset

# Add infrastructure to path
sys.path.append("/app")
from infrastructure.seaweedfs_storage import SeaweedFSStorage

# Initialize Ray
ray.init()

print("🚀 Ray initialized with SeaweedFS storage!")
print(f"Available resources: {ray.cluster_resources()}")

# Initialize storage
storage = SeaweedFSStorage()
experiment_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


class SyntheticDataset(Dataset):
    """Larger synthetic dataset for testing"""

    def __init__(self, size=10000, seq_length=128, vocab_size=50000):
        self.size = size
        self.seq_length = seq_length
        self.vocab_size = vocab_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Generate random sequence
        tokens = torch.randint(0, self.vocab_size, (self.seq_length,))
        return tokens


class MetricsCollector:
    def __init__(self, storage, experiment_name):
        self.storage = storage
        self.experiment_name = experiment_name
        self.metrics = []
        self.start_time = time.time()
        self.step_count = 0

    def log(self, **kwargs):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_time": time.time() - self.start_time,
            "step": self.step_count,
            **kwargs,
        }
        self.metrics.append(entry)
        self.step_count += 1

        # Print key metrics
        if "loss" in kwargs:
            print(
                f"[Step {self.step_count}] Loss: {kwargs['loss']:.4f}, "
                f"LR: {kwargs.get('learning_rate', 0):.6f}, "
                f"Throughput: {kwargs.get('samples_per_sec', 0):.1f} samples/sec"
            )

    def save_to_storage(self):
        """Save metrics to SeaweedFS"""
        try:
            path = self.storage.save_metrics(self.metrics, self.experiment_name)
            print(f"✅ Metrics saved to: {path}")
            return path
        except Exception as e:
            print(f"❌ Failed to save metrics: {e}")
            return None


@ray.remote(num_gpus=0.5 if ray.cluster_resources().get("GPU", 0) > 0 else 0)
def train_on_batch(batch_id, data_size, model_size=50_000_000):
    """Simulate training on a batch with realistic compute"""
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create a simple model
    model = nn.Sequential(
        nn.Embedding(50000, 512),
        nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, batch_first=True), num_layers=6),
        nn.Linear(512, 50000),
    ).to(device)

    # Simulate batch
    batch = torch.randint(0, 50000, (32, 128)).to(device)
    target = torch.randint(0, 50000, (32, 128)).to(device)

    # Forward pass
    start_time = time.time()
    output = model(batch)
    loss = nn.functional.cross_entropy(output.reshape(-1, 50000), target.reshape(-1))

    # Backward pass
    loss.backward()

    compute_time = time.time() - start_time

    # Collect GPU metrics if available
    gpu_metrics = {}
    if torch.cuda.is_available():
        gpu_metrics = {
            "gpu_memory_mb": torch.cuda.memory_allocated(0) / 1e6,
            "gpu_utilization": torch.cuda.utilization(0)
            if hasattr(torch.cuda, "utilization")
            else 0,
        }

    return {
        "batch_id": batch_id,
        "loss": float(loss.item()),
        "compute_time": compute_time,
        "device": str(device),
        "samples_processed": 32,
        **gpu_metrics,
    }


def main():
    # Configuration
    num_epochs = 3
    batches_per_epoch = 100
    batch_size = 32
    learning_rate = 0.001
    dataset_size = 10000

    print(f"\n📊 Training Configuration:")
    print(f"  - Dataset size: {dataset_size:,} samples")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Batches per epoch: {batches_per_epoch}")
    print(f"  - Total steps: {num_epochs * batches_per_epoch}")
    print(f"  - Experiment: {experiment_name}")

    # Create dataset
    dataset = SyntheticDataset(size=dataset_size)
    print(f"✅ Created synthetic dataset with {len(dataset):,} samples")

    # Initialize metrics collector
    metrics = MetricsCollector(storage, experiment_name)

    # Log initial state
    metrics.log(
        event="training_started",
        dataset_size=dataset_size,
        num_epochs=num_epochs,
        batches_per_epoch=batches_per_epoch,
        batch_size=batch_size,
        num_nodes=len(ray.nodes()),
        num_gpus=ray.cluster_resources().get("GPU", 0),
    )

    # Training loop
    print("\n🏃 Starting distributed training...")
    epoch_start_time = time.time()

    for epoch in range(num_epochs):
        epoch_losses = []
        batch_times = []

        # Submit batches for parallel processing
        futures = []
        for batch_id in range(batches_per_epoch):
            future = train_on_batch.remote(batch_id=batch_id, data_size=batch_size)
            futures.append(future)

        # Collect results
        results = ray.get(futures)

        # Process results and log metrics
        for result in results:
            epoch_losses.append(result["loss"])
            batch_times.append(result["compute_time"])

            # Log batch metrics
            metrics.log(
                epoch=epoch,
                batch_id=result["batch_id"],
                loss=result["loss"],
                compute_time=result["compute_time"],
                learning_rate=learning_rate * (0.95**epoch),  # Decay
                samples_per_sec=result["samples_processed"] / result["compute_time"],
                **{k: v for k, v in result.items() if k.startswith("gpu_")},
            )

        # Epoch summary
        epoch_time = time.time() - epoch_start_time
        avg_loss = np.mean(epoch_losses)
        total_samples = batches_per_epoch * batch_size

        metrics.log(
            event="epoch_completed",
            epoch=epoch,
            avg_loss=float(avg_loss),
            epoch_time=epoch_time,
            samples_per_sec=total_samples / epoch_time,
            avg_batch_time=np.mean(batch_times),
        )

        print(f"\n✅ Epoch {epoch + 1}/{num_epochs} completed:")
        print(f"   - Average loss: {avg_loss:.4f}")
        print(f"   - Epoch time: {epoch_time:.2f}s")
        print(f"   - Throughput: {total_samples / epoch_time:.1f} samples/sec")

        # Save metrics after each epoch
        metrics.save_to_storage()

        epoch_start_time = time.time()

    # Training completed
    total_time = sum(m.get("elapsed_time", 0) for m in metrics.metrics if m.get("elapsed_time"))
    metrics.log(
        event="training_completed",
        total_time=total_time,
        total_epochs=num_epochs,
        total_samples=num_epochs * batches_per_epoch * batch_size,
        final_loss=float(avg_loss),
    )

    # Final save
    final_path = metrics.save_to_storage()

    print("\n🎉 Training completed!")
    print(f"📊 Metrics saved to: {final_path}")
    print(f"⏱️  Total time: {total_time:.2f}s")

    # Save a model checkpoint (mock)
    if ray.cluster_resources().get("GPU", 0) > 0:
        mock_state = {
            "epoch": num_epochs,
            "loss": float(avg_loss),
            "metrics": metrics.metrics[-10:],  # Last 10 entries
        }
        checkpoint_path = storage.save_checkpoint(mock_state, num_epochs, experiment_name)
        print(f"💾 Checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
