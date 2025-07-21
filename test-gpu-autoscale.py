#!/usr/bin/env python3
"""Test GPU autoscaling and /fast directory access"""

import ray
import time

# Initialize Ray
ray.init(address='ray://<gpu-host>:31010')

print("🚀 Testing GPU autoscaling...")
print(f"📊 Initial cluster resources: {ray.cluster_resources()}")

# Create a simple GPU task
@ray.remote(num_gpus=0.5)
def test_gpu_access():
    import os
    import sys
    
    print("🎯 Running on GPU worker...")
    print(f"📍 Hostname: {os.uname().nodename}")
    
    # Check /fast directory
    if os.path.exists('/fast'):
        print("✅ /fast directory exists")
        print("📋 Contents of /fast:")
        os.system("ls -la /fast/")
        
        # Try to use dependencies from /fast
        sys.path.insert(0, '/fast/ray-pip-cache/lib/python3.11/site-packages')
        try:
            import torch
            print(f"✅ PyTorch {torch.__version__} loaded successfully!")
            print(f"🖥️ CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"   GPU: {torch.cuda.get_device_name(0)}")
        except ImportError as e:
            print(f"❌ Failed to import torch: {e}")
    else:
        print("❌ /fast directory not found")
    
    return "GPU test complete"

# Submit the task
print("📤 Submitting GPU task...")
future = test_gpu_access.remote()

# Wait for result
print("⏳ Waiting for GPU worker to be created...")
result = ray.get(future)
print(f"✅ Result: {result}")

# Check final resources
print(f"📊 Final cluster resources: {ray.cluster_resources()}")

ray.shutdown()