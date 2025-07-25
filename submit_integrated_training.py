#!/usr/bin/env python3
"""
Submit Integrated Training Job to Ray Cluster

This script submits our comprehensive training pipeline to the Ray cluster
with all monitoring and infrastructure integrations.
"""

import subprocess
import sys
import time
from pathlib import Path


def check_ray_cluster():
    """Check if Ray cluster is ready."""
    try:
        # Try to connect to Ray dashboard
        result = subprocess.run(
            ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "http://<gpu-host>:31011"],
            capture_output=True,
            text=True,
            timeout=10,
        )

        return result.returncode == 0 and result.stdout == "200"
    except:
        return False


def submit_training_job():
    """Submit training job to Ray cluster."""

    # Ray job submission command
    job_command = [
        "python",
        "/app/scripts/train_integrated_pipeline.py",
        "--config",
        "/app/configs/integrated_pipeline.yaml",
        "--ray-cluster",
    ]

    # Submit to Ray cluster
    submit_command = [
        "ray",
        "job",
        "submit",
        "--address",
        "http://<gpu-host>:31010",
        "--job-id",
        f"integrated-training-{int(time.time())}",
        "--runtime-env-json",
        '{"working_dir": "/app"}',
        "--",
    ] + job_command

    print("🚀 Submitting integrated training job to Ray cluster...")
    print(f"Command: {' '.join(submit_command)}")

    try:
        result = subprocess.run(submit_command, check=True)
        print("✅ Job submitted successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Job submission failed: {e}")
        return False


def main():
    print("🔄 Waiting for Ray cluster to be ready...")

    # Wait up to 10 minutes for cluster to be ready
    max_wait = 600  # 10 minutes
    wait_time = 0

    while wait_time < max_wait:
        if check_ray_cluster():
            print("✅ Ray cluster is ready!")
            break

        print(f"⏳ Waiting... ({wait_time}s/{max_wait}s)")
        time.sleep(30)
        wait_time += 30
    else:
        print("❌ Timeout waiting for Ray cluster to be ready")
        return False

    # Submit the training job
    success = submit_training_job()

    if success:
        print("\n📊 Monitor your training:")
        print("- Ray Dashboard: http://<gpu-host>:31011")
        print("- MLflow: http://<gpu-host>:30500")
        print("- Grafana: http://<gpu-host>:30301")
        print("- Prometheus: http://<gpu-host>:30090")

        print("\n🔍 Check job status:")
        print("ray job status --address http://<gpu-host>:31010")

        print("\n📋 View job logs:")
        print("ray job logs --address http://<gpu-host>:31010 <job-id>")

    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
