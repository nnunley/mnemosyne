#!/usr/bin/env python3
"""Test optimized Ray cluster with GPU."""

import os

import ray

print("🔍 Testing Optimized Ray Cluster...")

# Connect to optimized cluster
ray_address = "ray://sedd-ray-head-service-optimized:10001"
print(f"📡 Connecting to: {ray_address}")

try:
    ray.init(address=ray_address)
    print("✅ Connected to optimized Ray cluster!")

    # Check available resources
    resources = ray.available_resources()
    print(f"📊 Available resources: {resources}")

    # Test GPU availability
    @ray.remote(num_gpus=1)
    def test_gpu():
        import torch

        return {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

    print("\n🎮 Testing GPU access...")
    try:
        gpu_info = ray.get(test_gpu.remote())
        print(f"  CUDA available: {gpu_info['cuda_available']}")
        print(f"  GPU count: {gpu_info['device_count']}")
        if gpu_info["device_name"]:
            print(f"  GPU name: {gpu_info['device_name']}")
        print("✅ GPU test completed!")
    except Exception as e:
        print(f"⚠️ GPU test failed: {e}")

    ray.shutdown()
    print("\n✅ All tests completed!")

except Exception as e:
    print(f"❌ Connection failed: {e}")
    exit(1)
