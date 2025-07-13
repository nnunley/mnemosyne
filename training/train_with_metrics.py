import json
import os
import time
from datetime import datetime

import ray
import torch
from dotenv import load_dotenv

# Load environment variables
load_dotenv(".env")

# Try to import wandb and tensorboard
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️  wandb not available. Install with: pip install wandb")

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("⚠️  tensorboard not available. Install with: pip install tensorboard")


# Enhanced metrics collector with wandb and tensorboard support
class EnhancedMetricsCollector:
    def __init__(self, project_name="diffusion-model-training", experiment_name=None):
        self.metrics = []
        self.start_time = time.time()
        self.step_count = 0

        # Initialize wandb if available
        self.wandb_run = None
        if WANDB_AVAILABLE:
            try:
                self.wandb_run = wandb.init(
                    project=project_name,
                    name=experiment_name or f"training-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                    config={
                        "framework": "pytorch",
                        "architecture": "diffusion",
                        "distributed": "ray",
                    },
                )
                print("✅ Weights & Biases initialized")
            except Exception as e:
                print(f"⚠️  Failed to initialize wandb: {e}")
                self.wandb_run = None

        # Initialize tensorboard if available
        self.tensorboard_writer = None
        if TENSORBOARD_AVAILABLE:
            try:
                log_dir = f"runs/{experiment_name or datetime.now().strftime('%Y%m%d-%H%M%S')}"
                self.tensorboard_writer = SummaryWriter(log_dir)
                print(f"✅ TensorBoard initialized - logs in {log_dir}")
            except Exception as e:
                print(f"⚠️  Failed to initialize TensorBoard: {e}")
                self.tensorboard_writer = None

    def log_metrics(self, metrics_dict, step=None):
        """Log metrics with timestamp to all available backends"""
        if step is None:
            step = self.step_count
            self.step_count += 1

        entry = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_time": time.time() - self.start_time,
            "step": step,
            **metrics_dict,
        }
        self.metrics.append(entry)

        # Console output
        print(f"[METRICS] Step {step}: {json.dumps(metrics_dict, indent=2)}")

        # Log to wandb
        if self.wandb_run:
            try:
                self.wandb_run.log(metrics_dict, step=step)
            except Exception as e:
                print(f"⚠️  Failed to log to wandb: {e}")

        # Log to tensorboard
        if self.tensorboard_writer:
            try:
                for key, value in metrics_dict.items():
                    if isinstance(value, (int, float)):
                        self.tensorboard_writer.add_scalar(key, value, step)
                self.tensorboard_writer.flush()
            except Exception as e:
                print(f"⚠️  Failed to log to tensorboard: {e}")

    def save_metrics(self, filename="training_metrics.json"):
        """Save all metrics to file"""
        with open(filename, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"✅ Metrics saved to {filename}")

    def finish(self):
        """Clean up logging backends"""
        if self.wandb_run:
            self.wandb_run.finish()
            print("✅ Weights & Biases session finished")

        if self.tensorboard_writer:
            self.tensorboard_writer.close()
            print("✅ TensorBoard writer closed")


# Initialize Ray
ray.init("ray://localhost:10001")

print("🚀 Ray initialized with metrics tracking!")
print(f"Available resources: {ray.cluster_resources()}")

# Initialize enhanced metrics collector
metrics = EnhancedMetricsCollector(
    project_name="diffusion-model-training", experiment_name="sedd-mercury-integration"
)

# Log initial cluster state
metrics.log_metrics(
    {
        "event": "cluster_initialized",
        "resources": str(ray.cluster_resources()),
        "num_nodes": len(ray.nodes()),
        "num_gpus": ray.cluster_resources().get("GPU", 0),
    }
)


@ray.remote(num_gpus=1)
def train_batch_with_metrics(batch_id, epoch=0):
    import time

    import torch

    start_time = time.time()

    # Get device info
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = {}

    if torch.cuda.is_available():
        gpu_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "gpu_memory_allocated_mb": torch.cuda.memory_allocated(0) / 1e6,
            "gpu_memory_reserved_mb": torch.cuda.memory_reserved(0) / 1e6,
        }

    # Create model and data
    model = torch.nn.Sequential(
        torch.nn.Linear(512, 1024),
        torch.nn.ReLU(),
        torch.nn.Linear(1024, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 256),
    ).to(device)

    data = torch.randn(64, 512).to(device)  # Batch size 64
    target = torch.randn(64, 256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    losses = []
    for step in range(20):  # 20 steps per batch
        optimizer.zero_grad()
        output = model(data)
        loss = torch.nn.functional.mse_loss(output, target)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if step % 5 == 0:
            print(f"Epoch {epoch}, Batch {batch_id}, Step {step}, Loss: {loss.item():.4f}")

    # Calculate metrics
    end_time = time.time()
    training_time = end_time - start_time

    batch_metrics = {
        "batch_id": batch_id,
        "epoch": epoch,
        "device": str(device),
        "final_loss": losses[-1],
        "avg_loss": sum(losses) / len(losses),
        "min_loss": min(losses),
        "max_loss": max(losses),
        "training_time_seconds": training_time,
        "samples_per_second": (64 * 20) / training_time,  # 64 samples * 20 steps
        **gpu_info,
    }

    return batch_metrics


# Run distributed training with metrics
print("\n🏃 Starting distributed training with comprehensive metrics...")

num_epochs = 3
batches_per_epoch = 8

all_results = []

for epoch in range(num_epochs):
    print(f"\n📊 Starting Epoch {epoch + 1}/{num_epochs}")
    epoch_start = time.time()

    # Submit batch jobs
    futures = []
    for batch_id in range(batches_per_epoch):
        future = train_batch_with_metrics.remote(batch_id, epoch)
        futures.append(future)

    # Collect results
    results = ray.get(futures)
    all_results.extend(results)

    # Calculate epoch metrics
    epoch_losses = [r["final_loss"] for r in results]
    epoch_times = [r["training_time_seconds"] for r in results]
    total_samples = sum(r["samples_per_second"] * r["training_time_seconds"] for r in results)

    epoch_metrics = {
        "event": "epoch_completed",
        "epoch": epoch,
        "avg_loss": sum(epoch_losses) / len(epoch_losses),
        "min_loss": min(epoch_losses),
        "max_loss": max(epoch_losses),
        "total_time_seconds": time.time() - epoch_start,
        "avg_batch_time": sum(epoch_times) / len(epoch_times),
        "total_samples_processed": total_samples,
        "batches_completed": len(results),
    }

    metrics.log_metrics(epoch_metrics)

    print(f"\n✅ Epoch {epoch + 1} Summary:")
    print(f"  - Average Loss: {epoch_metrics['avg_loss']:.4f}")
    print(f"  - Min/Max Loss: {epoch_metrics['min_loss']:.4f} / {epoch_metrics['max_loss']:.4f}")
    print(f"  - Total Time: {epoch_metrics['total_time_seconds']:.2f}s")
    print(f"  - Samples/sec: {total_samples / epoch_metrics['total_time_seconds']:.2f}")

# Final metrics summary
print("\n📊 Training Complete! Final Summary:")
print(f"  - Total Epochs: {num_epochs}")
print(f"  - Total Batches: {len(all_results)}")
print(f"  - Final Loss: {all_results[-1]['final_loss']:.4f}")

# Log GPU utilization if available
if any("gpu_name" in r for r in all_results):
    gpu_results = [r for r in all_results if "gpu_name" in r]
    print(f"  - GPU Used: {gpu_results[0]['gpu_name']}")
    print(
        f"  - Avg GPU Memory: {sum(r['gpu_memory_allocated_mb'] for r in gpu_results) / len(gpu_results):.2f} MB"
    )

# Save all metrics
metrics.save_metrics("/tmp/training_metrics.json")

# Log final summary
metrics.log_metrics(
    {
        "event": "training_completed",
        "total_epochs": num_epochs,
        "total_batches": len(all_results),
        "final_loss": all_results[-1]["final_loss"],
    }
)

print(f"\n💾 Storage endpoints available:")
print(f"  - MinIO: {os.getenv('MINIO_ENDPOINT')}")
print(f"  - Redis: {os.getenv('REDIS_ENDPOINT')}")

ray.shutdown()
print("\n✅ Training with metrics complete!")
