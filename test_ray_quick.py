#!/usr/bin/env python3
"""Quick Ray test script."""

import os

import ray

print("🔍 Testing Ray connection...")

# Try to connect to Ray
ray_address = os.environ.get("RAY_ADDRESS", "ray://sedd-ray-cluster-head-svc:10001")
print(f"📡 Connecting to: {ray_address}")

try:
    ray.init(address=ray_address)
    print("✅ Connected to Ray!")

    # Simple test
    @ray.remote
    def hello():
        return "Hello from Ray!"

    result = ray.get(hello.remote())
    print(f"📨 Got result: {result}")

    # Check resources
    print(f"📊 Available resources: {ray.available_resources()}")

    ray.shutdown()
    print("✅ Test completed!")

except Exception as e:
    print(f"❌ Error: {e}")
    exit(1)
