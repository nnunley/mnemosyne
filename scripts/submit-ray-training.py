#!/usr/bin/env python3
"""
Submit training job to Ray cluster instead of running locally
This keeps your local machine responsive
"""

import os

import ray
from dotenv import load_dotenv
from ray.job_submission import JobSubmissionClient

# Load environment
load_dotenv(".env.cluster")

# Ray cluster address
RAY_ADDRESS = "http://<gpu-host>:30269"  # Ray dashboard

print("📤 Submitting training job to Ray cluster")
print("=" * 50)

# Training script to run on the cluster
training_script = """
import torch
import torch.nn as nn
import mlflow
import numpy as np
from datetime import datetime

# MLflow setup
mlflow.set_tracking_uri("http://<gpu-host>:30500")
mlflow.set_experiment("ray-cluster-training")

# Simple model for testing
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(100, 10)

    def forward(self, x):
        return self.fc(x)

# Training function
def train():
    with mlflow.start_run(run_name=f"ray_cluster_{datetime.now().strftime('%H%M%S')}"):
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        mlflow.log_param("model_type", "simple_test")
        mlflow.log_param("location", "ray_cluster")

        # Quick training loop
        for epoch in range(10):
            # Dummy data
            x = torch.randn(32, 100)
            y = torch.randint(0, 10, (32,))

            # Training step
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            # Log metrics
            mlflow.log_metric("loss", loss.item(), step=epoch)
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

        print("Training complete on Ray cluster!")
        return "Success"

if __name__ == "__main__":
    result = train()
    print(f"Result: {result}")
"""

# Submit job to Ray cluster
try:
    client = JobSubmissionClient(RAY_ADDRESS)

    # Create job
    job_id = client.submit_job(
        entrypoint="python script.py",
        runtime_env={
            "pip": ["torch", "mlflow", "numpy"],
            "working_dir": ".",
            "env_vars": {"PYTHONUNBUFFERED": "1"},
        },
        entrypoint_resources={"CPU": 2},
        metadata={"name": "cluster-training-job"},
    )

    print(f"✅ Job submitted to Ray cluster!")
    print(f"   Job ID: {job_id}")
    print(f"   Dashboard: {RAY_ADDRESS}")
    print(f"\n📊 Monitor progress:")
    print(f"   - Ray Dashboard: {RAY_ADDRESS}")
    print(f"   - MLflow: http://<gpu-host>:30500")

    # You can check job status without blocking
    print(f"\nTo check job status, run:")
    print(f'   python -c "from ray.job_submission import JobSubmissionClient; ')
    print(f"   client = JobSubmissionClient('{RAY_ADDRESS}'); ")
    print(f"   print(client.get_job_status('{job_id}'))\"")

except Exception as e:
    print(f"❌ Error submitting job: {e}")
    print("\nAlternative: Run training directly on the cluster by:")
    print("1. SSH into the Ray head pod")
    print("2. Run the training script there")
