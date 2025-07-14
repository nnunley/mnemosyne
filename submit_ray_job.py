#!/usr/bin/env python3
"""
Submit SEDD training job to Ray cluster
This runs the training directly on the Ray cluster
"""

import sys
from pathlib import Path

import ray
import yaml
from ray.job_submission import JobSubmissionClient


def submit_training_job():
    # Ray cluster address
    ray_address = "http://<gpu-host>:30265"  # Ray dashboard address

    # Create job submission client
    client = JobSubmissionClient(ray_address)

    # Training script to run on cluster
    training_script = """
import os
import sys
import torch
import yaml
from pathlib import Path

# Check GPU availability
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")

# Simple training loop for testing
print("Starting SEDD Phase 1 training on Ray cluster...")

# Import our modules
sys.path.append('.')
from train_sedd_phase1 import SEDDTrainer

# Load config
config_path = "configs/sedd_phase1_20250713_195124.yaml"
print(f"Loading config from {config_path}")

# Update config for cluster
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

# Force GPU usage
config['training']['device'] = 'cuda'

# Save updated config
with open('cluster_config.yaml', 'w') as f:
    yaml.dump(config, f)

# Start training
trainer = SEDDTrainer('cluster_config.yaml')
trainer.train()
"""

    # Prepare runtime environment
    runtime_env = {
        "working_dir": ".",
        "pip": [
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "datasets>=2.14.0",
            "tokenizers",
            "tqdm",
            "pyyaml",
            "mlflow",
        ],
        "env_vars": {
            "MLFLOW_TRACKING_URI": "http://<gpu-host>:30500",
            "CUDA_VISIBLE_DEVICES": "0",
        },
    }

    # Submit job
    print(f"Submitting SEDD training job to Ray cluster at {ray_address}")
    job_id = client.submit_job(
        entrypoint=f"python -c '{training_script}'",
        runtime_env=runtime_env,
        job_id=None,  # Auto-generate
        metadata={"name": "sedd-phase1-training"},
    )

    print(f"Job submitted successfully!")
    print(f"Job ID: {job_id}")
    print(f"Check status at: {ray_address}/#/jobs/{job_id}")

    # Monitor job status
    print("\nMonitoring job status...")
    import time

    while True:
        status = client.get_job_status(job_id)
        print(f"Status: {status}")

        if status.is_terminal():
            print(f"\nJob completed with status: {status}")

            # Get logs
            logs = client.get_job_logs(job_id)
            print("\nJob logs:")
            print("-" * 50)
            print(logs)
            break

        time.sleep(10)


if __name__ == "__main__":
    submit_training_job()
