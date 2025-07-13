"""
Simple training script to run on Ray cluster
"""
import os
from pathlib import Path

import ray

# Initialize Ray - when running on the pod, connect to local Ray
ray.init("ray://localhost:10001")

print("Ray initialized!")
print(f"Available resources: {ray.cluster_resources()}")


# Define a simple training task
@ray.remote(num_gpus=1)
def train_on_gpu(batch_id):
    import time

    import torch

    # Check GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Batch {batch_id} - Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Simulate training
    print(f"Training batch {batch_id}...")
    time.sleep(5)

    # Return mock results
    return {
        "batch_id": batch_id,
        "loss": 0.5 - (batch_id * 0.01),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


# Run distributed training simulation
print("\n🚀 Starting distributed training simulation...")

# Submit multiple GPU tasks
futures = []
for i in range(4):
    future = train_on_gpu.remote(i)
    futures.append(future)
    print(f"Submitted batch {i}")

# Wait for results
print("\n⏳ Waiting for results...")
results = ray.get(futures)

print("\n📊 Results:")
for result in results:
    print(
        f"Batch {result['batch_id']}: Loss={result['loss']:.3f}, Device={result['device']}, GPU={result['gpu_name']}"
    )

# Test storage access
print("\n💾 Storage configuration:")
print(f"MinIO: {os.getenv('MINIO_ENDPOINT', 'Not set')}")
print(f"Redis: {os.getenv('REDIS_ENDPOINT', 'Not set')}")

ray.shutdown()
print("\n✅ Training simulation complete!")
