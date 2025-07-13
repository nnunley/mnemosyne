#!/usr/bin/env python3
"""Test Ray cluster connectivity"""

import os

import ray
from dotenv import load_dotenv

# Load environment
load_dotenv(".env.cluster")

RAY_CLIENT_URL = os.getenv("RAY_CLIENT_URL", "ray://<gpu-host>:30004")
print(f"🔗 Testing Ray connection to: {RAY_CLIENT_URL}")

try:
    # Connect to Ray
    ray.init(address=RAY_CLIENT_URL, ignore_reinit_error=True)
    print("✅ Ray connected successfully!")

    # Get cluster resources
    resources = ray.cluster_resources()
    print(f"📊 Cluster resources: {resources}")

    # Simple test function
    @ray.remote
    def test_function(x):
        import socket

        return {"result": x * 2, "hostname": socket.gethostname(), "pid": os.getpid()}

    # Run test on cluster
    print("\n🏃 Running test tasks...")
    futures = [test_function.remote(i) for i in range(4)]
    results = ray.get(futures)

    print("\n📋 Results:")
    for i, result in enumerate(results):
        print(f"  Task {i}: {result}")

    print("\n✅ Ray cluster is working correctly!")

except Exception as e:
    print(f"❌ Ray connection failed: {e}")
    print("\n💡 Trying direct connection to head node...")

    try:
        # Try direct head node connection
        ray.init(address="ray://production-ray-head.ray-cluster.svc.cluster.local:10001")
        print("✅ Connected via internal service!")
    except Exception as e2:
        print(f"❌ Direct connection also failed: {e2}")

finally:
    if ray.is_initialized():
        ray.shutdown()
        print("\n👋 Ray connection closed")
