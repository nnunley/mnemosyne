#!/usr/bin/env python3
"""
Submit SEDD training job to Ray cluster using Kubernetes internal DNS
"""

import logging
import os
from pathlib import Path

import ray
from ray.job_submission import JobSubmissionClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    # Use environment variable or K8s internal DNS
    ray_address = os.getenv(
        "RAY_ADDRESS", "http://sedd-ray-head-service.ray-cluster.svc.cluster.local:8265"
    )

    # For external access from outside the cluster
    if os.getenv("EXTERNAL_ACCESS", "false").lower() == "true":
        ray_address = "http://<gpu-host>:31265"  # Using the NodePort

    logger.info(f"Connecting to Ray dashboard at: {ray_address}")

    # Create a job submission client
    client = JobSubmissionClient(ray_address)

    # Prepare the job
    job_id = client.submit_job(
        entrypoint="python train_sedd_phase1.py --config configs/sedd_phase1_20250713_195124.yaml",
        runtime_env={
            "pip": [
                "torch",
                "transformers",
                "datasets",
                "mlflow",
                "aim",
                "numpy",
                "scipy",
                "scikit-learn",
                "pyyaml",
                "tqdm",
            ],
            "working_dir": ".",
            "env_vars": {
                # Use K8s internal DNS for services
                "MLFLOW_TRACKING_URI": os.getenv(
                    "MLFLOW_TRACKING_URI", "http://mlflow-server.mlflow.svc.cluster.local:5000"
                ),
                "AIM_SERVER_URL": os.getenv(
                    "AIM_SERVER_URL", "aim://aim-server.aim-tracking.svc.cluster.local:53800"
                ),
                "AWS_ENDPOINT_URL": os.getenv(
                    "AWS_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
                ),
                "REDIS_URL": os.getenv(
                    "REDIS_URL", "redis://redis-service.ray-cluster.svc.cluster.local:6379"
                ),
                "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID", "admin"),
                "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY", "admin"),
                "S3_BUCKET": "sedd-checkpoints",
                "CUDA_VISIBLE_DEVICES": "0,1",
                "PYTHONUNBUFFERED": "1",
            },
        },
    )

    logger.info(f"Submitted job: {job_id}")
    logger.info("You can monitor the job at the Ray dashboard")
    logger.info(f"Dashboard URL: {ray_address}")

    # Wait for job completion (optional)
    if os.getenv("WAIT_FOR_COMPLETION", "false").lower() == "true":
        logger.info("Waiting for job completion...")
        result = client.wait_until_finish(job_id)
        logger.info(f"Job completed with status: {result}")

    return job_id


if __name__ == "__main__":
    main()
