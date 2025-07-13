#!/usr/bin/env python3
"""Test Ray cluster connectivity and GPU availability."""

import ray
import torch

try:
    # Connect to Ray cluster
    ray.init(address="ray://<gpu-host>:6379")

    # Check cluster resources
    print("🔍 Ray Cluster Info:")
    print(f"Nodes: {len(ray.nodes())}")
    print(f"Total CPUs: {ray.cluster_resources()['CPU']}")
    print(f"Total GPUs: {ray.cluster_resources().get('GPU', 0)}")
    print(f"Total Memory: {ray.cluster_resources()['memory'] / 1e9:.1f} GB")

    # Test GPU task
    @ray.remote(num_gpus=1)
    def check_gpu():
        return {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        }

    if ray.cluster_resources().get("GPU", 0) > 0:
        print("\n🎮 GPU Check:")
        result = ray.get(check_gpu.remote())
        for k, v in result.items():
            print(f"  {k}: {v}")
    else:
        print("\n⚠️  No GPUs detected in cluster")

    ray.shutdown()
    print("\n✅ Cluster test complete!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nMake sure:")
    print("1. Ray cluster is running on <gpu-host>")
    print("2. Port 6379 is accessible")
    print("3. You have ray[default] installed locally")
