import os

import ray
import torch

# Connect to Ray cluster
ray.init("ray://localhost:10001")

# Check resources
print("Ray cluster resources:")
print(ray.cluster_resources())


# Test GPU access
@ray.remote(num_gpus=1)
def test_gpu():
    import torch

    return {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU",
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
    }


# Test storage access
@ray.remote
def test_storage():
    return {
        "minio_endpoint": os.getenv("MINIO_ENDPOINT", "Not set"),
        "redis_endpoint": os.getenv("REDIS_ENDPOINT", "Not set"),
    }


# Run tests
print("\n🎮 GPU Test:")
gpu_result = ray.get(test_gpu.remote())
for k, v in gpu_result.items():
    print(f"  {k}: {v}")

print("\n💾 Storage Test:")
storage_result = ray.get(test_storage.remote())
for k, v in storage_result.items():
    print(f"  {k}: {v}")

print("\n✅ Ray cluster is ready for training!")

ray.shutdown()
