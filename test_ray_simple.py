import os

import ray

# Connect to Ray cluster
ray.init("ray://localhost:10001")

# Check resources
print("Ray cluster resources:")
resources = ray.cluster_resources()
print(f"  CPUs: {resources.get('CPU', 0)}")
print(f"  GPUs: {resources.get('GPU', 0)}")
print(f"  Memory: {resources.get('memory', 0) / 1e9:.2f} GB")


# Test basic task
@ray.remote
def hello():
    return "Hello from Ray!"


@ray.remote(num_gpus=1)
def gpu_task():
    return "GPU task scheduled!"


# Run tests
print(f"\nBasic test: {ray.get(hello.remote())}")
print(f"GPU test: {ray.get(gpu_task.remote())}")

print("\n✅ Ray cluster is working!")

ray.shutdown()
