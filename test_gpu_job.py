#!/usr/bin/env python3
"""Test GPU availability in Ray cluster"""
import os

import ray
import torch

print("🔍 Ray GPU Test")
print("=" * 50)

# Environment info
print(f"📍 Running on: {os.uname().nodename}")
print(f"🐍 Python: {os.sys.version}")
print(f"🔥 PyTorch: {torch.__version__}")
print(f"📡 Ray: {ray.__version__}")

# GPU info
print(f"\n🖥️  GPU Check:")
print(f"  - CUDA Available: {torch.cuda.is_available()}")
print(f"  - GPU Count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"    Memory: {props.total_memory / 1024**3:.1f} GB")

# Ray resources
if ray.is_initialized():
    resources = ray.available_resources()
    print(f"\n📊 Ray Resources:")
    for key, value in resources.items():
        print(f"  - {key}: {value}")

print("\n✅ Test completed!")
