#!/usr/bin/env python3
"""Quick training test with proper Ray configuration"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# Load environment variables
from dotenv import load_dotenv

load_dotenv(".env.cluster")

print("🚀 Quick Training Test with MLflow")
print("=" * 40)

# Configure Ray with environment variables
RAY_CLIENT_URL = os.getenv("RAY_CLIENT_URL", "ray://<gpu-host>:30001")
print(f"Ray URL: {RAY_CLIENT_URL}")

# Try Ray with proper URL
try:
    import ray

    ray.init(address=RAY_CLIENT_URL, ignore_reinit_error=True)
    print(f"✅ Ray connected: {ray.cluster_resources()}")
    RAY_AVAILABLE = True
except Exception as e:
    print(f"⚠️  Ray not available: {e}")
    RAY_AVAILABLE = False


# Quick training setup
class QuickLogger:
    def __init__(self):
        try:
            import mlflow

            os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30933"
            os.environ["AWS_ACCESS_KEY_ID"] = "any"
            os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

            mlflow.set_tracking_uri("http://<gpu-host>:30500")
            mlflow.set_experiment("quick-test")
            mlflow.start_run()
            self.mlflow = mlflow
            print("✅ MLflow connected")
        except Exception as e:
            print(f"❌ MLflow error: {e}")
            self.mlflow = None

    def log(self, metrics, step):
        if self.mlflow:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.mlflow.log_metric(k, v, step=step)

        # Console
        metrics_str = ", ".join(
            [f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in metrics.items()]
        )
        print(f"[Step {step}] {metrics_str}")

    def close(self):
        if self.mlflow:
            self.mlflow.end_run()


def main():
    logger = QuickLogger()

    # Simple model
    model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10), nn.Softmax(dim=1))

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Quick training
    print("\n🏃 Quick training simulation...")

    for step in range(20):  # Just 20 steps
        # Generate random data
        x = torch.randn(32, 100)
        y = torch.randint(0, 10, (32,))

        # Forward pass
        pred = model(x)
        loss = criterion(pred, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Calculate accuracy
        _, predicted = torch.max(pred.data, 1)
        accuracy = (predicted == y).float().mean()

        # Log metrics
        logger.log(
            {"loss": loss.item(), "accuracy": accuracy.item(), "step_time": 0.1}, step  # Simulated
        )

        time.sleep(0.1)  # Small delay to see progress

    logger.close()

    print(f"\n✅ Quick test completed!")
    print(f"📊 Check results: http://<gpu-host>:30500")


if __name__ == "__main__":
    main()
