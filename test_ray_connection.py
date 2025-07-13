#!/usr/bin/env python3
"""Test Ray connection with different address formats."""

import sys

import ray

addresses_to_try = [
    "<gpu-host>:10001",
    "<gpu-host>:6379",
    "<gpu-host>:10001",
    "<gpu-host>:6379",
]

for address in addresses_to_try:
    try:
        print(f"Trying to connect to: {address}")
        ray.init(address=address)
        print("✅ Connection successful!")

        resources = ray.available_resources()
        print(f"Available resources: {resources}")

        # Test a simple remote function
        @ray.remote
        def test_func():
            return "Hello from Ray!"

        result = ray.get(test_func.remote())
        print(f"Test function result: {result}")

        ray.shutdown()
        print(f"Success! Use address: {address}")
        sys.exit(0)

    except Exception as e:
        print(f"❌ Failed: {e}")
        try:
            ray.shutdown()
        except:
            pass
        print()

print("❌ All connection attempts failed")
sys.exit(1)
