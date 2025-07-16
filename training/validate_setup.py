#!/usr/bin/env python3
"""Validate training setup and connectivity"""

import os
import sys
import time

import ray
import torch

# Add app path
sys.path.append("/app")


def test_ray_connectivity():
    """Test Ray cluster connectivity"""
    print("🔍 Testing Ray connectivity...")

    try:
        # Try to connect to Ray cluster
        ray.init(address="ray://sedd-ray-cluster-head-svc:10001")
        print("✅ Connected to Ray cluster")

        # Check cluster resources
        resources = ray.cluster_resources()
        print(f"📊 Available resources: {resources}")

        # Test simple remote function
        @ray.remote
        def hello_ray():
            return "Hello from Ray!"

        result = ray.get(hello_ray.remote())
        print(f"📡 Remote function result: {result}")

        return True
    except Exception as e:
        print(f"❌ Ray connection failed: {e}")
        return False


def test_gpu_availability():
    """Test GPU availability"""
    print("\n🔍 Testing GPU availability...")

    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.device_count()} GPUs")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")

        # Test simple GPU operation
        try:
            x = torch.randn(1000, 1000).cuda()
            torch.matmul(x, x.t())
            print("✅ GPU computation successful")
            return True
        except Exception as e:
            print(f"❌ GPU computation failed: {e}")
            return False
    else:
        print("❌ CUDA not available")
        return False


def test_monitoring_connectivity():
    """Test monitoring system connectivity"""
    print("\n🔍 Testing monitoring connectivity...")

    # Test MLflow
    try:
        import mlflow

        os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
        os.environ[
            "MLFLOW_S3_ENDPOINT_URL"
        ] = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        os.environ["AWS_ACCESS_KEY_ID"] = "any"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

        client = mlflow.tracking.MlflowClient()
        experiments = client.list_experiments()
        print(f"✅ MLflow connected: {len(experiments)} experiments")
    except Exception as e:
        print(f"❌ MLflow connection failed: {e}")

    # Test Aim
    try:
        from aim import Run

        run = Run(repo="aim://aim-server.aim-tracking.svc.cluster.local:53800")
        print("✅ Aim connected")
        run.close()
    except Exception as e:
        print(f"❌ Aim connection failed: {e}")


def test_dataset_cache():
    """Test dataset cache directory"""
    print("\n🔍 Testing dataset cache...")

    cache_dir = "/fast/dataset-cache"
    if os.path.exists(cache_dir):
        print(f"✅ Cache directory exists: {cache_dir}")

        # Check permissions
        if os.access(cache_dir, os.W_OK):
            print("✅ Cache directory writable")
        else:
            print("❌ Cache directory not writable")

        # Check space
        try:
            stat = os.statvfs(cache_dir)
            free_space = stat.f_bavail * stat.f_frsize / 1e9
            print(f"📊 Available space: {free_space:.1f}GB")
        except Exception as e:
            print(f"❌ Could not check space: {e}")
    else:
        print(f"❌ Cache directory not found: {cache_dir}")


def main():
    """Run all validation tests"""
    print("🚀 Validating training setup...\n")

    tests = [
        ("Ray connectivity", test_ray_connectivity),
        ("GPU availability", test_gpu_availability),
        ("Monitoring connectivity", test_monitoring_connectivity),
        ("Dataset cache", test_dataset_cache),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"❌ {name} test failed with exception: {e}")
            results.append((name, False))

    print("\n📊 Validation Summary:")
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {name}: {status}")

    all_passed = all(result for _, result in results)
    if all_passed:
        print("\n🎉 All validation tests passed! Ready for training.")
    else:
        print("\n⚠️  Some validation tests failed. Check the issues above.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
