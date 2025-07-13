#!/usr/bin/env python3
"""Test monitoring infrastructure directly without Ray cluster"""

import sys
import time
from datetime import datetime

import numpy as np

print("🧪 Testing Monitoring Infrastructure")
print("=" * 40)

# Test 1: Aim
print("\n1️⃣ Testing Aim...")
try:
    from aim import Run

    run = Run(repo="aim://<gpu-host>:30580", experiment="direct-test")

    # Log some test metrics
    for i in range(10):
        run.track(np.random.random(), name="test_accuracy", step=i)
        run.track(2.5 - i * 0.1, name="test_loss", step=i)
        time.sleep(0.1)

    run.close()
    print("✅ Aim test successful!")
except Exception as e:
    print(f"❌ Aim test failed: {e}")

# Test 2: MLflow
print("\n2️⃣ Testing MLflow...")
try:
    import os

    import mlflow

    # Configure for SeaweedFS
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30933"
    os.environ["AWS_ACCESS_KEY_ID"] = "any"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

    mlflow.set_tracking_uri("http://<gpu-host>:30500")
    mlflow.set_experiment("direct-test")

    with mlflow.start_run():
        # Log some test metrics
        for i in range(10):
            mlflow.log_metric("test_accuracy", np.random.random(), step=i)
            mlflow.log_metric("test_loss", 2.5 - i * 0.1, step=i)

        # Log parameters
        mlflow.log_param("test_param", "direct_test")
        mlflow.log_param("timestamp", datetime.now().isoformat())

    print("✅ MLflow test successful!")
except Exception as e:
    print(f"❌ MLflow test failed: {e}")

# Test 3: Simple training simulation
print("\n3️⃣ Running simple training simulation...")
try:
    import torch
    import torch.nn as nn

    # Simple model
    model = nn.Linear(10, 1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # Training loop
    losses = []
    for epoch in range(50):
        # Generate fake data
        x = torch.randn(32, 10)
        y = torch.randn(32, 1)

        # Forward pass
        pred = model(x)
        loss = criterion(pred, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

    print(f"✅ Training simulation completed! Final loss: {losses[-1]:.4f}")

    # Log to monitoring systems if available
    if "run" in locals():
        run = Run(repo="aim://<gpu-host>:30580", experiment="training-sim")
        for i, loss in enumerate(losses):
            run.track(loss, name="training_loss", step=i)
        run.close()
        print("📊 Results logged to Aim")

except Exception as e:
    print(f"❌ Training simulation failed: {e}")

print(f"\n🎉 Monitoring test complete!")
print(f"📊 Check results at:")
print(f"  - Aim: http://<gpu-host>:30480")
print(f"  - MLflow: http://<gpu-host>:30500")
