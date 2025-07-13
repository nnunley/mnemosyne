#!/usr/bin/env python3
"""
Test Ray Kubernetes Deployment

This script tests the Ray cluster running in Kubernetes and ensures
it's properly configured for Titans training.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config.network_config import get_network_manager


def test_ray_connection():
    """Test connection to Ray cluster."""
    nm = get_network_manager()
    ray_address = nm.get_ray_address()

    print(f"🔍 Testing Ray connection: {ray_address}")

    try:
        import ray

        # Connect to Ray
        ray.init(ray_address)

        print("✅ Ray connection successful!")
        print(f"   Resources: {ray.cluster_resources()}")
        print(f"   Nodes: {len(ray.nodes())}")

        # Test simple remote function
        @ray.remote
        def test_function(x):
            import torch

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            return {
                "input": x,
                "device": str(device),
                "gpu_available": torch.cuda.is_available(),
                "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            }

        print("\n🔬 Testing remote function...")
        future = test_function.remote(42)
        result = ray.get(future)

        print(f"   Result: {result}")

        # Test GPU if available
        if result.get("gpu_available"):

            @ray.remote(num_gpus=1)
            def test_gpu():
                import torch

                return {
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_memory": torch.cuda.get_device_properties(0).total_memory / 1e9,
                }

            print("\n🎮 Testing GPU function...")
            gpu_future = test_gpu.remote()
            gpu_result = ray.get(gpu_future)
            print(f"   GPU: {gpu_result}")

        ray.shutdown()
        return True

    except Exception as e:
        print(f"❌ Ray connection failed: {e}")
        return False


def test_network_discovery():
    """Test network discovery and configuration."""
    print("\n🌐 Testing network discovery...")

    nm = get_network_manager()

    # Print current configuration
    print("📍 Current endpoints:")
    print(f"   Ray: {nm.get_ray_address()}")
    print(f"   MLflow: {nm.get_mlflow_uri()}")

    storage = nm.get_storage_endpoints()
    for name, endpoint in storage.items():
        print(f"   {name.title()}: {endpoint}")

    # Test connectivity
    print("\n🔍 Testing connectivity...")
    results = nm.test_all_connections()

    all_good = True
    for service, status in results.items():
        status_icon = "✅" if status else "❌"
        print(f"   {status_icon} {service}")
        if not status:
            all_good = False

    return all_good


def test_titans_config():
    """Test Titans configuration with networking."""
    print("\n⚙️  Testing Titans configuration...")

    try:
        from config.mnemosyne_config_networked import create_titans_config

        config = create_titans_config("balanced")

        print("✅ Titans config created successfully!")
        print(f"   Ray address: {config.training.ray_address}")
        print(f"   MLflow URI: {config.training.mlflow_tracking_uri}")
        print(f"   Checkpoint dir: {config.training.checkpoint_dir}")

        return True

    except Exception as e:
        print(f"❌ Titans config failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🧪 Testing Ray Kubernetes Setup for Titans")
    print("=" * 50)

    # Test network discovery
    network_ok = test_network_discovery()

    # Test Ray connection
    ray_ok = test_ray_connection()

    # Test Titans configuration
    mnemosyne_ok = test_titans_config()

    # Summary
    print("\n" + "=" * 50)

    if network_ok and ray_ok and mnemosyne_ok:
        print("🎉 All tests passed! Ray Kubernetes setup is working.")
        print("\nNext steps:")
        print("1. Run: python scripts/train_titans.py")
        print("2. Monitor at Ray Dashboard")
        print("3. Check MLflow for experiment tracking")
    else:
        print("⚠️  Some tests failed. Check the issues above.")

        if not network_ok:
            print("- Fix networking: python scripts/setup_networking.py")
        if not ray_ok:
            print("- Redeploy Ray: ./scripts/deploy-ray-cluster.sh")
        if not mnemosyne_ok:
            print("- Check Titans config dependencies")


if __name__ == "__main__":
    main()
