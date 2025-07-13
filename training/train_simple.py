import os
import time

import ray
import torch
from dotenv import load_dotenv

# Load environment variables
load_dotenv("/app/.env")

# Initialize Ray
ray.init("ray://localhost:10001")

print("🚀 Ray initialized!")
print(f"Available resources: {ray.cluster_resources()}")


@ray.remote(num_gpus=1)
def train_batch(batch_id):
    import time

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Batch {batch_id} - Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Simple training simulation
    model = torch.nn.Linear(100, 1).to(device)
    data = torch.randn(32, 100).to(device)
    target = torch.randn(32, 1).to(device)

    optimizer = torch.optim.Adam(model.parameters())

    for step in range(5):
        optimizer.zero_grad()
        output = model(data)
        loss = torch.nn.functional.mse_loss(output, target)
        loss.backward()
        optimizer.step()

        if step % 2 == 0:
            print(f"Batch {batch_id}, Step {step}, Loss: {loss.item():.4f}")

    return {
        "batch_id": batch_id,
        "final_loss": loss.item(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


# Run training
print("\n🏃 Starting training...")

futures = []
for i in range(4):
    future = train_batch.remote(i)
    futures.append(future)
    print(f"Submitted batch {i}")

print("\n⏳ Waiting for results...")
results = ray.get(futures)

print("\n📊 Results:")
for result in results:
    print(
        f"Batch {result['batch_id']}: Loss={result['final_loss']:.4f}, Device={result['device']}, GPU={result['gpu_name']}"
    )

print(
    f"\n💾 Storage available: MinIO={os.getenv('MINIO_ENDPOINT')}, Redis={os.getenv('REDIS_ENDPOINT')}"
)
print("✅ Training complete!")

ray.shutdown()
