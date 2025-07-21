#!/usr/bin/env python3
"""
Simple test script to generate MLflow metrics for testing the bridge
"""
import mlflow
import mlflow.pytorch
import torch
import time
import math
import random
import os

# Set MLflow tracking URI
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server.mlflow.svc.cluster.local:5000")
mlflow.set_tracking_uri(MLFLOW_URI)

# Set experiment name
EXPERIMENT_NAME = "sedd-simple-training"
mlflow.set_experiment(EXPERIMENT_NAME)

def simulate_training():
    """Simulate training with realistic metrics"""
    
    print(f"Starting MLflow test training...")
    print(f"MLflow URI: {MLFLOW_URI}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    
    with mlflow.start_run(run_name="test-training-metrics"):
        print("Started MLflow run")
        
        # Simulate training for 10 steps
        for step in range(10):
            # Simulate realistic training metrics
            base_loss = 4.0
            train_loss = base_loss * math.exp(-step * 0.1) + random.uniform(-0.1, 0.1)
            ce_loss = train_loss * 0.8 + random.uniform(-0.05, 0.05)
            entropy_loss = train_loss * 0.2 + random.uniform(-0.02, 0.02)
            perplexity = math.exp(train_loss)
            learning_rate = 5e-4 * (0.95 ** (step // 3))
            
            # GPU memory simulation
            gpu_memory_used = 8.0 + random.uniform(-0.5, 0.5)
            gpu_memory_reserved = 12.0 + random.uniform(-0.5, 0.5)
            
            # Log metrics
            mlflow.log_metric("train_loss", train_loss, step=step)
            mlflow.log_metric("ce_loss", ce_loss, step=step)
            mlflow.log_metric("entropy_loss", entropy_loss, step=step)
            mlflow.log_metric("perplexity", perplexity, step=step)
            mlflow.log_metric("learning_rate", learning_rate, step=step)
            mlflow.log_metric("gpu_memory_used", gpu_memory_used, step=step)
            mlflow.log_metric("gpu_memory_reserved", gpu_memory_reserved, step=step)
            mlflow.log_metric("step", step, step=step)
            
            print(f"Step {step}: loss={train_loss:.4f}, perplexity={perplexity:.2f}, lr={learning_rate:.2e}")
            
            # Wait 30 seconds between steps to allow bridge to collect metrics
            time.sleep(30)
        
        print("Training completed!")

if __name__ == "__main__":
    simulate_training()