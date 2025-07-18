#!/usr/bin/env python3
"""Quick test script to verify Ray cluster connectivity and GPU access."""

import os
import sys

import ray
import torch


def test_ray_connection():
    """Test Ray cluster connection."""
    print("🔍 Testing Ray cluster connection...")

    ray_address = os.environ.get("RAY_ADDRESS", "ray://sedd-ray-cluster-head-svc:10001")
    print(f"📡 Connecting to Ray at: {ray_address}")

    try:
        ray.init(address=ray_address)
        print("✅ Successfully connected to Ray cluster!")

        # Get cluster info
        nodes = ray.nodes()
        print(f"\n📊 Cluster nodes: {len(nodes)}")
        for i, node in enumerate(nodes):
            print(
                f"  Node {i}: {node.get('NodeName', 'unknown')} - "
                f"CPUs: {node.get('CPU', 0)}, GPUs: {node.get('GPU', 0)}"
            )

        # Test GPU availability
        @ray.remote(num_gpus=0.5)
        def test_gpu():
            import torch

            return {
                "cuda_available": torch.cuda.is_available(),
                "device_count": torch.cuda.device_count(),
                "device_names": [
                    torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
                ],
            }

        print("\n🎮 Testing GPU access...")
        gpu_info = ray.get(test_gpu.remote())
        print(f"  CUDA available: {gpu_info['cuda_available']}")
        print(f"  GPU count: {gpu_info['device_count']}")
        if gpu_info["device_names"]:
            print(f"  GPU names: {gpu_info['device_names']}")

        ray.shutdown()
        print("\n✅ Ray cluster test completed successfully!")
        return True

    except Exception as e:
        print(f"❌ Failed to connect to Ray: {e}")
        return False


def test_local_setup():
    """Test local environment."""
    print("\n🔍 Testing local environment...")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  Ray: {ray.__version__}")
    print(f"  CUDA available (local): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU count (local): {torch.cuda.device_count()}")


if __name__ == "__main__":
    print("🚀 Ray Cluster Setup Test\n")
    test_local_setup()
    test_ray_connection()
