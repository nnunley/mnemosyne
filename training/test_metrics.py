#!/usr/bin/env python3
"""Test script to verify metrics collection is working"""

import json
import os
import time
from datetime import datetime

import numpy as np
import ray
import torch

# Initialize Ray (when already inside a Ray cluster, just call init() with no args)
ray.init()

print("🚀 Ray initialized successfully!")
print(f"Available resources: {ray.cluster_resources()}")


# Create a simple metrics collector
class SimpleMetrics:
    def __init__(self):
        self.metrics = []
        self.start_time = time.time()

    def log(self, **kwargs):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_time": time.time() - self.start_time,
            **kwargs,
        }
        self.metrics.append(entry)
        print(f"[METRICS] {json.dumps(entry)}")

    def save(self, filename="/tmp/training_metrics.json"):
        with open(filename, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"✅ Metrics saved to {filename}")
        return filename


# Initialize metrics
metrics = SimpleMetrics()

# Log initial state
metrics.log(
    event="training_started",
    num_nodes=len(ray.nodes()),
    num_gpus=ray.cluster_resources().get("GPU", 0),
    device="cuda" if torch.cuda.is_available() else "cpu",
)

# Simple training simulation
print("\n🏃 Starting training simulation...")
for epoch in range(3):
    for step in range(5):
        # Simulate training step
        time.sleep(1)

        # Generate fake metrics
        loss = 2.5 - (epoch * 0.3) - (step * 0.05) + np.random.normal(0, 0.1)

        metrics.log(epoch=epoch, step=step, loss=float(loss), learning_rate=0.001, batch_size=32)

        print(f"Epoch {epoch}, Step {step}: loss={loss:.4f}")

# Save metrics
metrics_file = metrics.save()

# Also save to a more accessible location
try:
    import shutil

    shutil.copy(metrics_file, "/tmp/latest_metrics.json")
    print(f"✅ Metrics also copied to /tmp/latest_metrics.json")
except Exception as e:
    print(f"⚠️  Could not copy metrics: {e}")

print("\n✅ Training simulation complete!")
print(f"📊 Metrics saved to: {metrics_file}")
